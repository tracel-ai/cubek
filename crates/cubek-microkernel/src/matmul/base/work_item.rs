use crate::matmul::{MatmulDimensions, MatmulLayout, MatmulOperand, MatmulOperands, MatmulRead};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::Dimension;
use cubek_std::layout::stored::{Operand, Packing};
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::microkernel::OperandSource;
use cubek_std::value_element;

/// What a microkernel is handed to choose by: the elements it reads and writes and the one it
/// sums in, how each operand lies and the space their scales cut, how many rows it holds, and
/// where its product lands.
///
/// Its extents are the routine's: a routine tiles the problem into work items of the size its
/// microkernel states and masks the ones the problem's edge cuts short, so no choice depends on
/// them, but for the rows a microkernel holds whole.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MatmulWorkItem {
    pub elements: MatmulOperands<ElemType>,
    pub sum: ElemType,
    pub layouts: MatmulOperands<MatmulLayout>,
    /// The block-split space a packed operand puts the product in, where the microkernel
    /// multiplies by its scales as it reads it: none for float operands, or packed ones decoded
    /// before the microkernel sees them.
    pub blocks: Option<MatmulBlocks>,
    pub rows: MatmulRows,
    pub destination: MatmulDestination,
    pub dimensions: MatmulDimensions,
    /// Which elements its float inputs may be read in.
    pub reading: MatmulReading,
    /// Whether each operand is read along its buffer's own axes or gathered by a projection.
    pub sources: MatmulOperands<OperandSource>,
}

/// Which elements a product's float inputs may be read in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatmulReading {
    /// As stored, or `f32` inputs rounded to tf32, ten bits of mantissa, the matrix instruction
    /// an NVIDIA GPU offers `f32` operands, the sum staying `f32`: what a caller allowing tf32
    /// asks of an `f32` product.
    Rounded,
    /// As stored only.
    AsStored,
}

/// The block-split space packed operands put a product in: how each packed operand is stored, its
/// reads, its scales and their scheme, whose scales cut the space, and the extents the space
/// compiles in.
///
/// The extents are here because the blocks are compiled into the space: a float product's frees
/// `n` and `k`, and a packed one's cannot without a block-split space whose extents are dynamic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MatmulBlocks {
    pub packings: MatmulOperands<Option<Packing>>,
    /// Rows of the lhs, all of them: a microkernel that does not stage holds every one, so the
    /// rhs is read once; one that stages cuts them into boxes. A plane's own space holds the rows
    /// it holds instead ([`over_rows`](Self::over_rows)).
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

impl MatmulBlocks {
    /// The dimensions inside the blocks that some packed input's scales vary along: the tile engine
    /// windows a factor through extents it knows at expansion, so a launch compiles these in
    /// (the composition's `TiledPartitioning::kernel_compiling`).
    /// A packed lhs's scales vary along its rows, a packed rhs's along its columns, and both along
    /// `K`.
    pub fn scaled_dimensions(&self) -> Vec<Dimension> {
        MatmulOperand::INPUTS
            .into_iter()
            .filter(|&operand| self.packings.get(operand).is_some())
            .flat_map(|operand| {
                operand
                    .dims()
                    .map(|dim| MatmulDimensions::INSIDE_BLOCKS.of(dim))
            })
            .collect()
    }

    /// This space with every packed input at its finest reads, a word of values and, where its
    /// scales are bytes, one scale ([`Packing::finest`]): what a microkernel plans its step on
    /// before it widens its reads to the step ([`within`](Self::within)).
    pub fn finest(&self) -> Self {
        Self {
            packings: self
                .packings
                .map(|input, packing| packing.map(|packing| packing.finest(Self::across(input)))),
            ..*self
        }
    }

    /// This space with every packed input at the widest reads that a run of `run` values and a
    /// window of `window` along `K` hold whole ([`Packing::read_within`]): the reads a microkernel
    /// whose units read runs of `run` from a window of `window` takes. `None` where an input's do
    /// not fit.
    pub fn within(&self, run: usize, window: usize) -> Option<Self> {
        let mut packings = self.packings;
        for input in MatmulOperand::INPUTS {
            if let Some(packing) = self.packings.get(input) {
                let read = packing.read_within(Self::across(input), run, window)?;
                packings = packings.with(input, Some(read));
            }
        }
        Some(Self { packings, ..*self })
    }

    /// This space over `rows` rows of the lhs, its reads unchanged: what a plane that holds `rows`
    /// plans on and is compiled with, so every product whose rows it holds runs one kernel. The
    /// product's own rows stay its routine's to bind.
    pub fn over_rows(&self, rows: usize) -> Self {
        Self { m: rows, ..*self }
    }

    /// This space with every packed input read a scale block at a time ([`Packing::by_block`]):
    /// what a microkernel whose units load one block of one row with its scale plans on. `None`
    /// where an input reads no block whole.
    pub fn by_block(&self) -> Option<Self> {
        let mut packings = self.packings;
        for input in MatmulOperand::INPUTS {
            if let Some(packing) = self.packings.get(input) {
                packings = packings.with(input, Some(packing.by_block()?));
            }
        }
        Some(Self { packings, ..*self })
    }

    /// This space with every packed input read `words` words to a load in tile order, spanning
    /// whole scale blocks along `K` on one row ([`Packing::by_load`]). `None` where an input
    /// cannot be read that wide.
    ///
    /// # Assumptions
    ///
    /// - `words > 0`; a zero word count or a width that does not span whole scale blocks in tile
    ///   order returns `None`.
    ///
    /// # Guarantees
    ///
    /// - Returns `Some` with every packed input's packing updated via [`Packing::by_load`] and
    ///   unpacked inputs left unchanged, or `None` if any packed input cannot be read `words`
    ///   words to a load.
    pub fn by_load(&self, words: usize) -> Option<Self> {
        let mut packings = self.packings;
        for input in MatmulOperand::INPUTS {
            if let Some(packing) = self.packings.get(input) {
                packings = packings.with(input, Some(packing.by_load(Self::across(input), words)?));
            }
        }
        Some(Self { packings, ..*self })
    }

    /// This space with `K` counted in the words both packed inputs lie in, each word read whole and
    /// each block scale alone ([`Packing::in_words`]): what a microkernel that multiplies a word of
    /// codes by another at once plans on. `None` where an input is not packed in words along `K` of
    /// as many values as the other's, in rows, under scales covering whole words.
    ///
    /// # Guarantees
    ///
    /// - [`m`](Self::m) and [`n`](Self::n) are as they were, and [`k`](Self::k) is the words of a
    ///   row.
    pub fn in_words(&self) -> Option<Self> {
        let (lhs, rhs) = (self.packings.lhs?, self.packings.rhs?);
        let values_per_word = lhs.scheme.num_quants();
        let alike = values_per_word == rhs.scheme.num_quants()
            && [lhs, rhs].iter().all(|input| input.operand.lined() == K);
        let packings = MatmulOperands {
            lhs: Some(lhs.in_words()?),
            rhs: Some(rhs.in_words()?),
            ..self.packings
        };
        alike.then(|| Self {
            packings,
            k: self.k / values_per_word,
            ..*self
        })
    }

    /// What one read of `operand` and of its scales brings: a float one's a value, no scales.
    pub fn operand(&self, operand: MatmulOperand) -> Operand {
        self.packings
            .get(operand)
            .map_or(Operand::plain(), |packing| packing.operand)
    }

    /// What one read of each operand and of its scales brings.
    pub fn operands(&self) -> MatmulOperands<Operand> {
        MatmulOperands::all(()).map(|operand, ()| self.operand(operand))
    }

    /// The two dimensions `dimension` becomes: the blocks the scales of the operand grouping it
    /// make of it, and the position inside one. A dimension no scale groups is one block over the
    /// whole of it.
    ///
    /// # Assumptions
    ///
    /// - `dimension` is `M`, `N` or `K`.
    ///
    /// # Panics
    ///
    /// On any other dimension.
    pub fn dimensions(&self, dimension: Dimension) -> [(Dimension, usize); 2] {
        let extent = self.extent(dimension);
        let grouping = MatmulOperand::INPUTS
            .map(|operand| self.operand(operand))
            .into_iter()
            .find(|operand| operand.grouping(dimension, extent).is_some());
        grouping
            .unwrap_or(Operand::plain())
            .dimensions(dimension, extent)
    }

    /// What `dimension` measures.
    ///
    /// # Assumptions
    ///
    /// - `dimension` is `M`, `N` or `K`.
    ///
    /// # Panics
    ///
    /// On any other dimension.
    pub fn extent(&self, dimension: Dimension) -> usize {
        match dimension {
            M => self.m,
            N => self.n,
            K => self.k,
            _ => panic!("{dimension:?} is not one of the product's dimensions"),
        }
    }

    /// The dims dense rows along `rows` by `columns`, `step` apart, are restated in over the
    /// block-split space: the same bytes, one dim for each dimension, `(dimension, extent,
    /// stride)`, coarsest first. A dim's blocks are left out where there is one, the tensor
    /// constant along them; its inside always stays, so the tensor is a matrix.
    ///
    /// # Assumptions
    ///
    /// - `rows` and `columns` are each `M`, `N` or `K`.
    ///
    /// # Panics
    ///
    /// On any other dimension.
    pub fn restated_dims(
        &self,
        rows: Dimension,
        columns: Dimension,
        step: usize,
    ) -> Vec<(Dimension, usize, usize)> {
        let mut dims = Vec::new();
        for (dim, dim_step) in [(rows, step), (columns, 1)] {
            let [(blocks, block_count), (inside, inside_count)] = self.dimensions(dim);
            if block_count > 1 {
                dims.push((blocks, block_count, inside_count * dim_step));
            }
            dims.push((inside, inside_count, dim_step));
        }
        dims
    }
}

impl MatmulBlocks {
    /// The dimension an input's matrix lies across: its rows' dimension, `M` for the lhs and `N`
    /// for the rhs.
    fn across(input: MatmulOperand) -> Dimension {
        match input {
            MatmulOperand::Lhs => M,
            _ => N,
        }
    }
}

impl MatmulWorkItem {
    /// This item over `blocks`, the same space with its packed inputs read as `blocks` states:
    /// what a microkernel that re-reads them plans on.
    pub fn with_blocks(&self, blocks: MatmulBlocks) -> Self {
        Self {
            blocks: Some(blocks),
            ..*self
        }
    }

    /// The element its inputs may be rounded to for a matrix instruction: tf32 where both are
    /// `f32` and float, and the reading allows it; none otherwise.
    pub fn rounded(&self) -> Option<ElemType> {
        let f32 = ElemType::Float(FloatKind::F32);
        let rounds = self.reading == MatmulReading::Rounded
            && self.blocks.is_none()
            && self.elements.lhs == f32
            && self.elements.rhs == f32;
        rounds.then_some(ElemType::Float(FloatKind::TF32))
    }

    /// This item with both inputs read in `read`; the output and the sum stay as they are.
    pub fn read_as(&self, read: ElemType) -> Self {
        Self {
            elements: MatmulOperands {
                lhs: read,
                rhs: read,
                out: self.elements.out,
            },
            ..*self
        }
    }

    /// The element this item's packed inputs are decoded into to be contracted: a float input's,
    /// the output's where both are packed.
    pub fn decoded_element(&self) -> ElemType {
        let packings = self.packings();
        MatmulOperand::INPUTS
            .into_iter()
            .find(|&input| packings.get(input).is_none())
            .map_or(self.elements.out, |input| self.elements.get(input))
    }

    /// How a microkernel that decodes this item's packed inputs reads each: a packed one
    /// dequantized at [`decoded_element`](Self::decoded_element), a float one as bound.
    pub fn decoding_reads(&self) -> MatmulOperands<MatmulRead> {
        let element = self.decoded_element();
        let packings = self.packings();
        packings.map(|_, packing| match packing {
            Some(_) => MatmulRead::Dequantized(element),
            None => MatmulRead::AsBound,
        })
    }

    /// Its packed inputs' packings, none for a float item.
    pub fn packings(&self) -> MatmulOperands<Option<Packing>> {
        self.blocks
            .map_or(MatmulOperands::all(None), |blocks| blocks.packings)
    }

    /// The product a cube's planes contract once it has decoded this item's packed inputs into
    /// its stages: both inputs at [`decoded_element`](Self::decoded_element), over the dimensions
    /// inside a block, the rows tiled. A packed input's stage lies as its words run, a float
    /// one's as its buffer does.
    pub fn decoded(&self) -> Self {
        let element = self.decoded_element();
        let packings = self.packings();
        Self {
            elements: MatmulOperands {
                lhs: element,
                rhs: element,
                out: self.elements.out,
            },
            sum: self.sum,
            layouts: self
                .layouts
                .map(|operand, layout| match packings.get(operand) {
                    Some(packing) => MatmulLayout::of_packing(&packing, operand),
                    None => layout,
                }),
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: self.destination,
            dimensions: MatmulDimensions::INSIDE_BLOCKS,
            reading: self.reading,
            sources: self.sources,
        }
    }

    /// This item with its packed inputs read as they are stored, where each is packed into values
    /// that name an element, float codes ([`value_element`]), and its float input, if any, as it
    /// is: what a plane that reads packed values and their scales as they lie contracts, the
    /// block-scaled instruction over two such inputs, or a fragment that decodes one as it loads
    /// beside a float one. `None` where an input is packed into values no element names.
    pub fn as_stored(&self) -> Option<Self> {
        let blocks = self.blocks?;
        let stored = |packing: Option<Packing>, element: ElemType| match packing {
            None => Some(element),
            Some(packing) => value_element(packing.scheme.value),
        };
        Some(Self {
            elements: MatmulOperands {
                lhs: stored(blocks.packings.lhs, self.elements.lhs)?,
                rhs: stored(blocks.packings.rhs, self.elements.rhs)?,
                out: self.elements.out,
            },
            ..*self
        })
    }

    /// Whether both inputs are packed and read as the codes they store
    /// ([`as_stored`](Self::as_stored)), which only a block-scaled instruction reads as they lie.
    pub fn both_stored_as_codes(&self) -> bool {
        let Some(blocks) = self.blocks else {
            return false;
        };
        MatmulOperand::INPUTS.into_iter().all(|input| {
            blocks.packings.get(input).is_some_and(|packing| {
                value_element(packing.scheme.value) == Some(self.elements.get(input))
            })
        })
    }

    /// The elements a kernel of every matmul product defines, in the order it names them: the sum,
    /// the lhs, the rhs, the output.
    pub fn kernel_elements(&self) -> [ElemType; 4] {
        [
            self.sum,
            self.elements.lhs,
            self.elements.rhs,
            self.elements.out,
        ]
    }
}

/// How a launch holds a product's rows: every row whole, compiled into the kernel beside an rhs
/// read once, or tiled, the rows one more extent the launch reads: the kind of rows a work item
/// holds ([`MatmulRows`]). What a launch compiles in and how it binds the lhs both follow
/// from it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatmulRowsKind {
    /// Every row held whole: the power of two at or above them compiled in, the rows past the
    /// product's masked, every other extent read at launch.
    Whole,
    /// The rows tiled: every extent read at launch.
    Tiled,
}

impl MatmulRowsKind {
    /// The product's dimensions a launch holding its rows this way reads at launch rather than
    /// compiling in, so one kernel serves every product they tell apart. A batch or a case's own
    /// dimension is the launch's to add.
    pub fn dynamic_dimensions(self) -> &'static [Dimension] {
        match self {
            Self::Whole => &[N, K],
            Self::Tiled => &[M, N, K],
        }
    }
}

/// How many rows of the lhs a work item holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatmulRows {
    /// As many as the routine's box cuts: the work item is a tile of them.
    Tiled,
    /// Every row, this many of them, held in registers beside each step of the rhs.
    Whole(usize),
}

/// Where a product lands.
///
/// A microkernel reads it for what a sink cannot take: a fragment's store intrinsic, which writes
/// through an address, and an add, which reads the cell back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatmulDestination {
    /// A buffer: an address every write lands at.
    Buffer,
    /// A call each line of the product is handed to, with no address and nothing to read back: a
    /// fused element-wise tail runs in it. It is written a line at a time, each cell once. A sink
    /// may also consume each finished tile instead of storing it, so a routine that accepts one
    /// hands it every result it computes rather than writing through its tile.
    Sink,
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
    use cubek_std::layout::tile_order;
    use cubek_std::matmul_dimensions::{KB, KI, MI, NI};

    /// The NVFP4 packing a tile-order operand carries, packed down `k`.
    fn nvfp4() -> Option<Packing> {
        Some(Packing {
            operand: Operand::packed(K, 8, K, cubek_std::NVFP4_BLOCK, 4),
            scheme: tile_order::nvfp4_scheme(),
        })
    }

    fn blocks(packings: MatmulOperands<Option<Packing>>) -> MatmulBlocks {
        MatmulBlocks {
            packings,
            m: 33,
            n: 4096,
            k: 4096,
        }
    }

    /// The rows inside the one block along `M` are left to the launch only where no scale varies
    /// along them: a packed rhs's scales leave them free, a packed lhs's compile them in, as the
    /// tile engine windows the lhs's scales through their extent at expansion.
    #[test]
    fn only_a_packed_lhs_compiles_its_rows_in() {
        let rhs = blocks(MatmulOperands {
            rhs: nvfp4(),
            ..MatmulOperands::all(None)
        });
        assert_eq!(rhs.scaled_dimensions(), [KI, NI]);
        let both = blocks(MatmulOperands {
            lhs: nvfp4(),
            rhs: nvfp4(),
            out: None,
        });
        assert_eq!(both.scaled_dimensions(), [MI, KI, KI, NI]);
    }

    /// Signed 8-bit integers of an input over `dimensions`, packed along `K` under blocks of 32.
    fn integers(dimensions: [Dimension; 2]) -> Option<Packing> {
        let block = [32, 1];
        let (store, block) = match dimensions[0] == K {
            true => (QuantStore::PackedU32(1), &block[..]),
            false => (QuantStore::PackedU32(0), &block[..1]),
        };
        let scales = BlockScale::per_block(block, ScaleDtype::F16);
        let scheme = QuantScheme::new(QuantValue::Q8S, store).with_levels([scales]);
        Some(Packing {
            operand: Operand::of_scheme(&scheme, K, dimensions)?,
            scheme,
        })
    }

    /// Two inputs of four values a word have a space in words, of a quarter of the values of `K`
    /// and as many blocks.
    #[test]
    fn a_product_of_words_counts_k_in_them() {
        let values = blocks(MatmulOperands {
            lhs: integers([M, K]),
            rhs: integers([K, N]),
            out: None,
        });
        let words = values.in_words().expect("both lie in words along K");
        assert_eq!((words.m, words.n, words.k), (33, 4096, 1024));
        assert_eq!(words.dimensions(K), [(KB, 128), (KI, 8)]);
        assert_eq!(values.dimensions(K), [(KB, 128), (KI, 32)]);
    }

    /// A float input lies in no words of codes, and words of eight values are not multiplied by
    /// words of four.
    #[test]
    fn inputs_whose_words_do_not_match_have_no_space_in_words() {
        let float_lhs = blocks(MatmulOperands {
            rhs: integers([K, N]),
            ..MatmulOperands::all(None)
        });
        assert_eq!(float_lhs.in_words(), None);
        let narrower_rhs = blocks(MatmulOperands {
            lhs: integers([M, K]),
            rhs: nvfp4(),
            out: None,
        });
        assert_eq!(narrower_rhs.in_words(), None);
    }

    #[test]
    fn decoded_preserves_sink_destination() {
        let f16 = ElemType::Float(FloatKind::F16);
        let item = MatmulWorkItem {
            elements: MatmulOperands::all(f16),
            sum: ElemType::Float(FloatKind::F32),
            layouts: MatmulOperands::all(MatmulLayout::Row),
            blocks: Some(blocks(MatmulOperands {
                rhs: nvfp4(),
                ..MatmulOperands::all(None)
            })),
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Sink,
            dimensions: MatmulDimensions::MNK,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        };
        assert_eq!(item.decoded().destination, MatmulDestination::Sink);
    }
}
