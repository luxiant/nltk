//! Integration tests for the top-level `nltk` facade covering `core-1` re-exports
//! (`probability`, `tree`, `parse::dependencygraph`, and root convenience types).

use nltk::parse::dependencygraph::{ConllStyle, DependencyGraph as DepGraphSub};
use nltk::probability::{
    ConditionalProbDist, ConditionalProbDistI, ELEProbDist, KneserNeyProbDist, ProbDistI,
    SimpleGoodTuringProbDist, add_logs, entropy,
};
use nltk::tree::{
    CnfFactor, CnfOptions, CollapseUnaryOptions, TreeNode, TreePosition, UnCnfOptions,
    chomsky_normal_form, collapse_unary, un_chomsky_normal_form,
};
use nltk::{
    ConditionalFreqDist, DependencyGraph, FreqDist, ImmutableTree, NltkError, ProbabilisticTree,
    Tree,
};

#[test]
fn top_level_facade_exposes_core_convenience_types_and_modules() {
    let fdist = FreqDist::from_iter_checked(["the", "cat", "sat", "the"]).unwrap();
    assert_eq!(fdist.n(), 4);
    assert_eq!(fdist.max(), Some(&"the"));

    let cfd = ConditionalFreqDist::from_pairs([("det", "the"), ("noun", "cat")]).unwrap();
    let cpd = ConditionalProbDist::new(&cfd, |fd| ELEProbDist::new(fd.clone(), Some(4))).unwrap();
    assert_eq!(cpd.conditions(), vec![&"det", &"noun"]);

    let tree = Tree::from_string("(S (NP (DT the) (NN cat)) (VP (VBD sat)))").unwrap();
    let imm: ImmutableTree = tree.clone().freeze();
    let ptree = ProbabilisticTree::from_tree(tree, 0.75).unwrap();
    assert_eq!(imm.leaves(), vec!["the", "cat", "sat"]);
    assert!((ptree.prob() - 0.75).abs() < 1e-12);

    let dg = DependencyGraph::from_conll("the\tDT\t2\tNMOD\ncat\tNN\t3\tSUB\nsat\tVBD\t0\tROOT\n")
        .unwrap();
    let dg_sub =
        DepGraphSub::from_conll("the\tDT\t2\tNMOD\ncat\tNN\t3\tSUB\nsat\tVBD\t0\tROOT\n").unwrap();
    assert_eq!(dg, dg_sub);
}

#[test]
fn core_pipeline_e2e_probability_tree_and_dependency() {
    // 1. Estimate trigram probabilities and verify base-2 log / entropy helpers.
    let trigrams = FreqDist::from_iter_checked([
        ("the", "cat", "sat"),
        ("the", "cat", "sat"),
        ("the", "cat", "ran"),
        ("a", "cat", "slept"),
    ])
    .unwrap();
    let kn = KneserNeyProbDist::new(trigrams, None).unwrap();
    assert!(kn.prob(&("the", "cat", "sat")) > 0.0);
    assert!(kn.prob(&("the", "cat", "slept")) > 0.0);
    assert!((add_logs(-1.0, -1.0).unwrap() - 0.0).abs() < 1e-12);

    let sgt_fd = FreqDist::from_counts([("a", 1), ("b", 1), ("c", 2), ("d", 4), ("e", 8)]).unwrap();
    let sgt = SimpleGoodTuringProbDist::new(sgt_fd, None).unwrap();
    assert!(entropy(&sgt).unwrap() > 0.0);
    assert!(sgt.sample_at(0.5).unwrap().is_some());

    // 2. Count immutable syntax trees inside FreqDist and run CNF/un-CNF roundtrip.
    let mut parsed = Tree::from_string(
        "(S (NP (DT the) (JJ big) (NN cat)) (VP (VBD chased) (NP (DT a) (NN mouse))))",
    )
    .unwrap();
    let snapshot = parsed.clone();
    collapse_unary(&mut parsed, &CollapseUnaryOptions::default());
    chomsky_normal_form(
        &mut parsed,
        &CnfOptions::default()
            .with_factor(CnfFactor::Right)
            .with_horz_markov(Some(2))
            .with_vert_markov(1),
    )
    .unwrap();
    assert!(parsed.subtrees().iter().all(|sub| sub.len() <= 2));
    un_chomsky_normal_form(&mut parsed, &UnCnfOptions::default());
    assert_eq!(parsed, snapshot);

    let tree_counts =
        FreqDist::from_iter_checked([parsed.clone().freeze(), snapshot.freeze()]).unwrap();
    assert_eq!(tree_counts.b(), 1);
    assert_eq!(tree_counts.n(), 2);

    let view = parsed.parented_view();
    assert_eq!(
        view.parent(&TreePosition::new(vec![0, 1])),
        Some(TreePosition::new(vec![0]))
    );
    assert!(parsed.pretty_print().contains("chased"));

    // 3. Parse dependency graph, convert to Tree, serialize CoNLL/DOT, and block cycles.
    let conll = "John\tNNP\t2\tSUB\nloves\tVBZ\t0\tROOT\nMary\tNNP\t2\tOBJ\n";
    let dg = DependencyGraph::from_conll(conll).unwrap();
    assert_eq!(dg.contains_cycle(), None);
    let dep_tree = dg.to_tree().unwrap();
    assert_eq!(
        dep_tree,
        Tree::new(
            "loves".to_string(),
            vec![
                TreeNode::Leaf("John".to_string()),
                TreeNode::Leaf("Mary".to_string()),
            ],
        )
    );
    assert_eq!(dg.triples().unwrap().len(), 2);
    assert_eq!(dg.to_conll(ConllStyle::FourColumn).unwrap(), conll);
    assert!(dg.to_dot().unwrap().contains("2 -> 1 [label=\"SUB\"]"));

    let cyclic = DependencyGraph::from_conll("w1\tX\t2\tdep\nw2\tX\t1\tdep\n").unwrap();
    assert!(cyclic.contains_cycle().is_some());
    assert!(matches!(
        cyclic.to_tree(),
        Err(NltkError::Domain {
            module: "dependency",
            ..
        })
    ));
}
