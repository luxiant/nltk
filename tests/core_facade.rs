//! Integration tests for the top-level `nltk` facade covering the complete `core` arc
//! (`probability`, `tree`, `parse::dependencygraph`, `featstruct`, `grammar`, `sem::logic`,
//! `ResourceDecoder` integration, and root convenience types).

use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use nltk_resf::data::DataFinder;
use nltk_resf::featstruct::{Bindings, FeatKey, UnifyConfig, subsumes, unify};
use nltk_resf::grammar::{
    CfgDecoder, DEFAULT_CNF_PADDING, DependencyGrammarDecoder, FeatureGrammarDecoder, PcfgDecoder,
};
use nltk_resf::parse::dependencygraph::{ConllStyle, DependencyGraph as DepGraphSub};
use nltk_resf::probability::{
    ConditionalProbDist, ConditionalProbDistI, ELEProbDist, KneserNeyProbDist, ProbDistI,
    SimpleGoodTuringProbDist, add_logs, entropy,
};
use nltk_resf::sem::logic::{Expression, LogicDecoder, ReduceConfig, Type, Variable};
use nltk_resf::tree::{
    CnfFactor, CnfOptions, CollapseUnaryOptions, TreeNode, TreePosition, UnCnfOptions,
    chomsky_normal_form, collapse_unary, un_chomsky_normal_form,
};
use nltk_resf::{
    CFG, ConditionalFreqDist, DependencyGrammar, DependencyGraph, FeatDict, FeatList, FeatStruct,
    FeatureGrammar, FreqDist, ImmutableTree, NltkError, Nonterminal, PCFG, ProbabilisticProduction,
    ProbabilisticTree, Production, SecurityErrorKind, Tree, induce_pcfg,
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

#[test]
fn core_2_facade_exposes_featstruct_grammar_and_sem_logic_e2e() {
    // 1. Root convenience types for FeatStruct/FeatDict/FeatList & Grammar.
    let dict = FeatDict::from_string("NP[NUM='sg', PER=3]").unwrap();
    let list = FeatList::from_string("[1, 'two', ?x]").unwrap();
    assert_eq!(dict.len(), 3);
    assert_eq!(list.len(), 3);

    let cfg = CFG::from_string("S -> NP VP\nNP -> 'Kim'\nVP -> 'walks'\n").unwrap();
    assert_eq!(cfg.productions().len(), 3);
    let _p: &Production = &cfg.productions()[0];
    let pcfg = PCFG::from_string("S -> 'a' [0.4] | 'b' [0.6]\n").unwrap();
    let _pp: &ProbabilisticProduction = &pcfg.productions()[0];
    let dg = DependencyGrammar::from_string("'walks' -> 'Kim'\n").unwrap();
    assert!(dg.contains("walks", "Kim"));

    // 2. Tree::from_string -> Tree::productions() -> induce_pcfg roundtrip.
    let t1 = Tree::from_string("(S (NP (Det the) (N dog)) (VP (V chased) (NP (Det a) (N cat))))")
        .unwrap();
    let t2 = Tree::from_string("(S (NP (Det a) (N cat)) (VP (V chased) (NP (Det the) (N dog))))")
        .unwrap();
    let mut prods = t1.productions();
    prods.extend(t2.productions());
    let induced = induce_pcfg(Nonterminal::new("S").unwrap(), &prods).unwrap();
    assert!(
        induced
            .check_coverage(&["the", "a", "dog", "cat", "chased"])
            .is_ok()
    );
    let cnf = CFG::new(Nonterminal::new("S").unwrap(), prods)
        .chomsky_normal_form(DEFAULT_CNF_PADDING, false)
        .unwrap();
    assert!(cnf.is_chomsky_normal_form());

    // 3. FeatureGrammar rule + FeatStruct unification + nltk_resf::sem::logic beta reduction.
    let fcfg = FeatureGrammar::from_string(
        "% start S\n\
         S[SEM=<?vp(?np)>] -> NP[NUM=?n, SEM=?np] VP[NUM=?n, SEM=?vp]\n\
         NP[NUM='sg', SEM=<john>] -> 'John'\n\
         VP[NUM='sg', SEM=<\\x.walk(x)>] -> 'walks'\n",
    )
    .unwrap();
    assert_eq!(fcfg.productions().len(), 3);

    let rule_lhs = fcfg.productions()[0].lhs();
    let rule_np = fcfg.productions()[0].rhs()[0].as_nonterminal().unwrap();
    let rule_vp = fcfg.productions()[0].rhs()[1].as_nonterminal().unwrap();
    let lex_np = fcfg.productions()[1].lhs();
    let lex_vp = fcfg.productions()[2].lhs();

    let mut bindings = Bindings::new();
    let np_u = unify(rule_np, lex_np, Some(&mut bindings))
        .unwrap()
        .unwrap();
    let vp_u = unify(rule_vp, lex_vp, Some(&mut bindings))
        .unwrap()
        .unwrap();
    assert!(subsumes(rule_np, &np_u).unwrap());
    assert!(subsumes(rule_vp, &vp_u).unwrap());

    let resolved_s = rule_lhs.substitute_bindings(&bindings).unwrap();
    assert_eq!(resolved_s.to_string(), "S[SEM=<walk(john)>]");
    let sem_val = resolved_s.get(&FeatKey::name("SEM")).unwrap();
    let expected_expr = Expression::from_string("walk(john)").unwrap();
    assert_eq!(
        sem_val,
        &nltk_resf::featstruct::FeatValue::Expression(expected_expr)
    );

    // Verify logic typechecking and non-terminating lambda DoS guard via nltk_resf::sem::logic.
    let typed = Expression::from_string("exists x.walk(x)").unwrap();
    let sig = typed.typecheck(None).unwrap();
    assert_eq!(
        sig.get("walk"),
        Some(&Type::complex(Type::Entity, Type::Truth))
    );
    let omega = Expression::from_string(r"(\X.X(X))(\X.X(X))").unwrap();
    assert!(matches!(
        omega.simplify_with_config(&ReduceConfig::default().with_max_beta_steps(16)),
        Err(NltkError::Domain {
            module: "logic",
            ..
        })
    ));
    let cyclic_a = FeatStruct::from_string("[F=(1)[], G->(1)]").unwrap();
    let cyclic_b = FeatStruct::from_string("[F=[H=(2)[]], G->(2)]").unwrap();
    assert!(matches!(
        cyclic_a.unify_with_config(
            &cyclic_b,
            None,
            &UnifyConfig::default().with_allow_cycles(false),
        ),
        Err(NltkError::Domain {
            module: "featstruct",
            ..
        })
    ));
    let _v = Variable::new("?x").unwrap();

    // 4. DataFinder::load_with + all 5 ResourceDecoders + SafeRoot & pickle rejection.
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("nltk_facade_core2_{stamp}"));
    fs::create_dir_all(&dir).unwrap();

    fs::write(
        dir.join("toy.cfg"),
        "S -> NP VP\nNP -> 'Kim'\nVP -> 'walks'\n",
    )
    .unwrap();
    fs::write(dir.join("toy.pcfg"), "S -> 'a' [0.5] | 'b' [0.5]\n").unwrap();
    fs::write(
        dir.join("sem.fcfg"),
        "% start S\nS[SEM=<?vp(?np)>] -> NP[SEM=?np] VP[SEM=?vp]\n",
    )
    .unwrap();
    fs::write(dir.join("dep.cfg"), "'walks' -> 'Kim'\n").unwrap();
    fs::write(
        dir.join("axioms.fol"),
        "# comment\nall x.(man(x) -> mortal(x))\n",
    )
    .unwrap();
    fs::write(dir.join("blocked.pickle"), b"pickle-payload").unwrap();

    let finder = DataFinder::new(vec![dir.clone()]);
    assert_eq!(
        finder
            .load_with("toy.cfg", &CfgDecoder::default())
            .unwrap()
            .productions()
            .len(),
        3
    );
    assert_eq!(
        finder
            .load_with("toy.pcfg", &PcfgDecoder::default())
            .unwrap()
            .productions()
            .len(),
        2
    );
    assert_eq!(
        finder
            .load_with("sem.fcfg", &FeatureGrammarDecoder::default())
            .unwrap()
            .productions()
            .len(),
        1
    );
    assert!(
        finder
            .load_with("dep.cfg", &DependencyGrammarDecoder::default())
            .unwrap()
            .contains("walks", "Kim")
    );
    assert_eq!(
        finder
            .load_with("axioms.fol", &LogicDecoder::default())
            .unwrap()
            .len(),
        1
    );
    assert!(matches!(
        finder.load_with("blocked.pickle", &CfgDecoder::default()),
        Err(NltkError::SecurityViolation {
            kind: SecurityErrorKind::UnsafeDeserialization,
            ..
        })
    ));

    let _ = fs::remove_dir_all(&dir);
}
