/// What one line of an input's binding holds, for a fill that reads the input a line at a time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatmulLines {
    /// The values the input is stored as, along the dimension it is bound innermost along: a float
    /// input's elements, a packed one's words. A float input the statement's
    /// [`decoded_stage`](crate::matmul::MatmulStatement::decoded_stage) reads at another element
    /// is bound as its words.
    AsStored,
    /// The words a float input's values lie in, along the dimension it is bound innermost along,
    /// whatever its element: the fill decodes each value apart.
    Words,
    /// The words the input's values lie in, along `K`, whichever dimension it is bound innermost
    /// along: a col rhs bound as the product states it, whose fill lands each run of `K` across the
    /// rows of its stage.
    WordsAlongK,
    /// Whole words of a packed input's codes, along `K`, which the statement's
    /// [`planned_space`](crate::matmul::MatmulStatement::planned_space) counts in words
    /// ([`MatmulBlocks::in_words`](crate::matmul::MatmulBlocks::in_words)): the kernel computes on a
    /// word at once and nothing decodes it.
    WholeWords,
}
