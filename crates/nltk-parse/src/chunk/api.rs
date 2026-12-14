//! Core chunk parsing interface (`ChunkParserI`) and standard `ChunkTree` type aliases.

use nltk_resf_core::tree::{Tree, TreeNode};
use nltk_resf_infra::Result;

use crate::chunk::util::ChunkScore;

// DD:DQ-123 — Unify ChunkTree on Tree<String, (String, String)> matching ConllChunkTree and pos_tag.
/// Standard shallow chunk tree whose internal nodes carry chunk labels (such as `"S"`, `"NP"`,
/// `"ORGANIZATION"`) and whose leaves are `(word, pos_tag)` pairs.
pub type ChunkTree = Tree<String, (String, String)>;

/// Single child node inside a [`ChunkTree`]: either a chunk subtree or an unchunked `(word, pos)` leaf.
pub type ChunkNode = TreeNode<String, (String, String)>;

// DD:F-1 — Preserve Python NLTK ChunkParserI contract as a thread-safe Rust trait.
// DD:DQ-123 — Define Send + Sync ChunkParserI with parse, parse_tree, parse_sents, and evaluate.
/// Thread-safe interface for identifying non-overlapping linguistic chunks in POS-tagged text.
pub trait ChunkParserI: Send + Sync {
    /// Chunk a single POS-tagged sentence into a [`ChunkTree`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if the input violates validation,
    /// resource-bound, or domain constraints for this implementation.
    fn parse(&self, tokens: &[(String, String)]) -> Result<ChunkTree>;

    /// Chunk (or further cascade-chunk) an existing [`ChunkTree`].
    ///
    /// The default implementation flattens `tree` to its `(word, pos)` leaves and delegates to
    /// [`Self::parse`]. Cascading chunkers such as [`crate::chunk::RegexpParser`] override this
    /// to preserve existing subtrees.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if the input violates validation,
    /// resource-bound, or domain constraints for this implementation.
    fn parse_tree(&self, tree: &ChunkTree) -> Result<ChunkTree> {
        let leaves: Vec<(String, String)> = tree.leaves().into_iter().cloned().collect();
        self.parse(&leaves)
    }

    /// Apply [`Self::parse`] to each POS-tagged sentence in `sents`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if the input violates validation,
    /// resource-bound, or domain constraints for this implementation.
    fn parse_sents(&self, sents: &[&[(String, String)]]) -> Result<Vec<ChunkTree>> {
        let mut out = Vec::with_capacity(sents.len());
        for sent in sents {
            out.push(self.parse(sent)?);
        }
        Ok(out)
    }

    /// Evaluate this chunk parser against gold-standard chunk trees and return a [`ChunkScore`].
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if the input violates validation,
    /// resource-bound, or domain constraints for this implementation.
    fn evaluate(&self, gold: &[ChunkTree]) -> Result<ChunkScore> {
        let mut score = ChunkScore::new();
        for correct in gold {
            let leaves: Vec<(String, String)> = correct.leaves().into_iter().cloned().collect();
            let guessed = self.parse(&leaves)?;
            score.score(correct, &guessed)?;
        }
        Ok(score)
    }

    /// Alias for [`Self::evaluate`], matching upstream `ChunkParserI.accuracy(gold)`.
    ///
    /// # Errors
    ///
    /// Returns an [`NltkError`](nltk_resf_infra::NltkError) if the input violates validation,
    /// resource-bound, or domain constraints for this implementation.
    fn accuracy(&self, gold: &[ChunkTree]) -> Result<ChunkScore> {
        self.evaluate(gold)
    }
}
