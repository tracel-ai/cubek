//! A source listing blocks of keys read as pools of pages of one block each
//! ([`BlockPageReader`]).

use crate::kernels::{
    AttentionCache, AttentionVisibility, CacheScales, INDEXED_VISIBILITY_UNREAD,
    KEY_BLOCK_SPLITS_A_PAGE, KEY_BLOCKS_UNPLACED, KvSource, UnitBlockPagesAttentionArgs,
    UnitBlockPagesAttentionBlueprint, UnitBlockPagesAttentionProblem,
    UnitBlockPagesAttentionRoutine,
};
#[cfg(doc)]
use crate::kernels::{BLOCK_PAGES_UNCOUNTED, KeyBlocks, PAGE_TABLE_UNREAD};
use core::num::NonZeroUsize;
use cubecl::client::Client;
use cubecl::ir::{ElemType, UIntKind};
use cubecl::tile::launch::Decline;
use cubecl::zspace::Shape;
use cubecl::zspace::metadata::Metadata;
use cubek_std::Hardware;
use cubek_std::routine::{Grid, Routine};
use cubek_std::tensor::PlainTensor;

/// Reads a source listing blocks of keys as an ordinary paged one, composing its lists with its
/// pages on the device ([`UnitBlockPagesAttentionRoutine`]).
pub struct BlockPageReader {
    client: Client,
    hw: Hardware,
}

impl BlockPageReader {
    /// Reads sources living on `client`.
    pub fn new(client: &Client) -> Self {
        Self {
            client: client.clone(),
            hw: Hardware::from_client(client),
        }
    }

    /// `kv` read as pools of pages of one block each, where it lists blocks, `visibility` the one
    /// the attention reading it scores at: each buffer viewed as blocks of its own positions, and a
    /// table naming each sequence's listed blocks in order, composed with the cache's page table
    /// where the cache lies in pages. A cache laid out as sequences is each sequence's one page.
    /// The key head of a block is a stride of the view, so every query of a group reads the keys
    /// of its head, and a block's positions are read as they lie, contiguous within it. A source
    /// that lists no blocks is as it is.
    ///
    /// # Assumptions
    ///
    /// `kv`'s buffers are as it says they lie ([`KvSource::admit`]).
    ///
    /// # Guarantees
    ///
    /// Whatever the tables hold, the composed table names no block past the view: a listed block
    /// past its sequence's pages lies in their last page, and a page past the pool is its last
    /// page. A table of no entry, over no sequence, is its own composed table, nothing launched.
    /// A decline comes before anything is allocated or launched.
    ///
    /// # Errors
    ///
    /// [`INDEXED_VISIBILITY_UNREAD`] at any visibility but [`AttentionVisibility::Attended`],
    /// [`KEY_BLOCK_SPLITS_A_PAGE`] where a block straddles a page or the key and value buffers
    /// place their blocks apart, [`KEY_BLOCKS_UNPLACED`] where a buffer leaves a block no place of
    /// its own, [`PAGE_TABLE_UNREAD`] for a list of other sequences, [`BLOCK_PAGES_UNCOUNTED`]
    /// where a `u32` does not count the lists' entries, and a grid of one unit an entry the device
    /// does not spawn.
    pub fn read(&self, kv: KvSource, visibility: AttentionVisibility) -> Result<KvSource, Decline> {
        let Some(pools) = Self::pools(&kv, visibility)? else {
            return Ok(kv);
        };
        let shape = pools.table.shape();
        let problem = UnitBlockPagesAttentionProblem {
            sequences_count: shape[0],
            listed_count: shape[1],
            blocks_per_page_count: pools.key.page_block_count,
        };
        let table = match problem.entry_count() {
            0 => pools.table.clone(),
            _ => self.composed(&problem, &pools, kv.pages)?,
        };
        Ok(KvSource {
            pages: Some(table),
            cache: AttentionCache::Float {
                key: pools.key.view,
                value: pools.value.view,
                scales: pools.scales,
                blocks: None,
            },
        })
    }
}

impl BlockPageReader {
    /// The pools of one block each `kv`'s buffers are viewed as, where it lists blocks: every
    /// check [`read`](Self::read) makes, nothing allocated.
    ///
    /// # Errors
    ///
    /// As [`read`](Self::read), but for the block-pages routine's declines.
    fn pools(
        kv: &KvSource,
        visibility: AttentionVisibility,
    ) -> Result<Option<BlockPools>, Decline> {
        let AttentionCache::Float {
            key,
            value,
            scales,
            blocks: Some(blocks),
        } = &kv.cache
        else {
            return Ok(None);
        };
        if visibility != AttentionVisibility::Attended {
            return Err(INDEXED_VISIBILITY_UNREAD);
        }
        let sequences = kv
            .pages
            .as_ref()
            .map_or(key.shape()[0], |pages| pages.shape()[0]);
        KvSource::admit_table(&blocks.table, sequences)?;
        let key_pool = BlockPool::of(key, blocks.position_count)?;
        let value_pool = BlockPool::of(value, blocks.position_count)?;
        let placed = |pool: &BlockPool| (pool.page_step_block_count, pool.page_block_count);
        if placed(&key_pool) != placed(&value_pool) {
            return Err(KEY_BLOCK_SPLITS_A_PAGE);
        }
        Ok(Some(BlockPools {
            key: key_pool,
            value: value_pool,
            table: blocks.table.clone(),
            scales: scales.clone(),
        }))
    }

    /// The table of `pools` the block-pages launch for `problem` composes, `pages` the cache's
    /// page table, `None` for a cache laid out as sequences.
    ///
    /// # Errors
    ///
    /// What the block-pages routine declines of `problem`.
    fn composed(
        &self,
        problem: &UnitBlockPagesAttentionProblem,
        pools: &BlockPools,
        pages: Option<PlainTensor>,
    ) -> Result<PlainTensor, Decline> {
        let launch = UnitBlockPagesAttentionRoutine::prepare_first_served(&self.hw, problem)?;
        let pages = pages.unwrap_or_else(|| self.sequence_pages(pools.key.page_count));
        self.table(problem, &launch, pools, &pages)
    }

    /// The table naming each of `page_count` sequences laid out as sequences its one page.
    fn sequence_pages(&self, page_count: usize) -> PlainTensor {
        let pages: Vec<u32> = (0..page_count as u32).collect();
        PlainTensor::from_u32s(&self.client, &[page_count, 1], &pages)
    }

    /// The `u32` table `[b, n]` naming in the key pool's view each sequence's listed blocks of
    /// `pools`, where `pages` (`[b, pages_per_sequence]`) names each sequence's pages of the
    /// cache, written by the block-pages `launch` prepared for `problem`.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the device refuses the launch's grid.
    fn table(
        &self,
        problem: &UnitBlockPagesAttentionProblem,
        launch: &(UnitBlockPagesAttentionBlueprint, Grid),
        pools: &BlockPools,
        pages: &PlainTensor,
    ) -> Result<PlainTensor, Decline> {
        let (_, table) = PlainTensor::empty_contiguous(
            &self.client,
            pools.table.shape().clone(),
            ElemType::UInt(UIntKind::U32),
        );
        UnitBlockPagesAttentionRoutine::launch(
            &self.client,
            problem,
            launch,
            UnitBlockPagesAttentionArgs {
                blocks: &pools.table,
                pages,
                block_pages: &table,
                page_step_block_count: pools.key.page_step_block_count,
                last_page: pools.key.page_count - 1,
            },
        )?;
        Ok(table)
    }
}

/// A source's key and value buffers each viewed as a pool of pages of one block each, with the
/// listed blocks they read and the scales the source states.
#[derive(Debug, Clone)]
pub struct BlockPools {
    pub key: BlockPool,
    pub value: BlockPool,
    /// The `u32` blocks `[b, n]` each sequence reads ([`KeyBlocks::table`]).
    pub table: PlainTensor,
    pub scales: CacheScales,
}

/// One buffer of a cache viewed as a pool of pages of one block each: `[blocks, kv, size, ·]`,
/// its first dim stepping a block of positions of the cache's first key head, its key heads a
/// stride on, so a block and a key head name the block's positions of that head.
#[derive(Debug, Clone)]
pub struct BlockPool {
    pub view: PlainTensor,
    /// Blocks a page of the cache holds.
    pub page_block_count: usize,
    /// Blocks the view steps from the start of one page of the cache to the next.
    pub page_step_block_count: usize,
    /// Pages, or sequences, the buffer holds.
    pub page_count: usize,
}

impl BlockPool {
    /// `buffer`, `[pages, kv, page_size, ·]`, viewed as blocks of `size` positions: as many as the
    /// listed blocks can reach, every block of every page's first key head.
    ///
    /// # Errors
    ///
    /// [`KEY_BLOCKS_UNPLACED`] where there is no page or the positions lie at stride zero, and
    /// [`KEY_BLOCK_SPLITS_A_PAGE`] where `size` does not tile a page or a page's stride is not a
    /// whole number of blocks.
    pub fn of(buffer: &PlainTensor, size: NonZeroUsize) -> Result<Self, Decline> {
        let (shape, strides) = (buffer.shape(), &buffer.binding().strides);
        let size = size.get();
        let block_stride = size * strides[2];
        if shape[0] == 0 || block_stride == 0 {
            return Err(KEY_BLOCKS_UNPLACED);
        }
        if !shape[2].is_multiple_of(size) || !strides[0].is_multiple_of(block_stride) {
            return Err(KEY_BLOCK_SPLITS_A_PAGE);
        }
        let page_block_count = shape[2] / size;
        let page_step_block_count = strides[0] / block_stride;
        let blocks = (shape[0] - 1) * page_step_block_count + page_block_count;
        let view = buffer.viewed(Metadata::new(
            Shape::from(vec![blocks, shape[1], size, shape[3]]),
            vec![block_stride, strides[1], strides[2], strides[3]],
        ));
        Ok(Self {
            view,
            page_block_count,
            page_step_block_count,
            page_count: shape[0],
        })
    }
}
