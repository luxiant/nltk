//! End-to-end integration tests verifying the top-level `nltk_resf::sem` and `nltk_resf::inference`
//! facade re-exports, `nltk_resf::sem::logic` continuity, cross-layer parse-to-semantics pipelines,
//! security bounds, and conditional real-data parity.

use std::path::PathBuf;
use std::sync::Arc;

use nltk_resf::data::DataFinder;
use nltk_resf::pathsec::SafeRoot;
use nltk_resf::redos::{BoundedRegex, RedosLimits};
use nltk_resf::tree::{Tree, TreeNode};
use nltk_resf::{
    Assignment, CooperStore, DRS, DependencyGraph, DiscourseTester, DrtExpression, DrtGlue,
    FeatureEarleyChartParser, FeatureGrammar, Glue, Model, NltkError, Prover, ResolutionProver,
    TableauProver, Valuation, read_valuation,
};

// DD:DQ-170 — Prefer NLTK_DATA (OS path-list) over sibling nltk-original checkout.
fn real_nltk_data_finder() -> Option<DataFinder> {
    if let Some(val) = std::env::var_os("NLTK_DATA") {
        let dirs: Vec<PathBuf> = std::env::split_paths(&val)
            .filter(|p| !p.as_os_str().is_empty() && p.is_dir())
            .collect();
        if !dirs.is_empty() {
            return Some(DataFinder::new(dirs));
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidate = manifest_dir
        .parent()?
        .join("nltk-original")
        .join("nltk_data")
        .join("packages");
    if candidate.is_dir() {
        Some(DataFinder::new(vec![candidate]))
    } else {
        None
    }
}

#[test]
fn test_facade_sem_logic_continuity_and_parse_to_model_e2e() {
    // Existing nltk_resf::sem::logic path remains fully preserved alongside expanded nltk_resf::sem.
    let logic_expr =
        nltk_resf::sem::logic::Expression::from_string("all x.(dog(x) -> bark(x))").unwrap();
    assert_eq!(
        logic_expr,
        nltk_resf::sem::Expression::from_string("all y.(dog(y) -> bark(y))").unwrap()
    );

    let grammar = FeatureGrammar::from_string(
        r#"
% start S
S[SEM=<?subj(?vp)>] -> NP[SEM=?subj] VP[SEM=?vp]
NP[SEM=<?det(?n)>] -> Det[SEM=?det] N[SEM=?n]
Det[SEM=<\P Q.all x.(P(x) -> Q(x))>] -> 'every'
Det[SEM=<\P Q.exists x.(P(x) & Q(x))>] -> 'a'
N[SEM=<\x.girl(x)>] -> 'girl'
N[SEM=<\x.dog(x)>] -> 'dog'
VP[SEM=<?v(?obj)>] -> TV[SEM=?v] NP[SEM=?obj]
TV[SEM=<\X y.X(\x.chase(y,x))>] -> 'chases'
"#,
    )
    .unwrap();
    let parser = FeatureEarleyChartParser::new(grammar);
    let interps =
        nltk_resf::sem::util::interpret_sents_with(&["every girl chases a dog"], &parser, "SEM")
            .unwrap();
    assert_eq!(interps[0].len(), 1);

    let val: Valuation =
        read_valuation("girl => {g1, g2}\ndog => {d1, d2}\nchase => {(g1, d1), (g2, d2)}\n")
            .unwrap();
    let dom = val.domain();
    let model = Model::new(dom.clone(), val).unwrap();
    let g = Assignment::empty(dom);

    let evals = nltk_resf::sem::util::evaluate_sents_with(
        &["every girl chases a dog"],
        &parser,
        &model,
        &g,
        "SEM",
    )
    .unwrap();
    assert_eq!(
        evals[0][0].2,
        nltk_resf::sem::evaluate::EvalValue::Bool(true)
    );
}

#[test]
fn test_facade_drt_provers_and_discourse_e2e() {
    let d1 = DRS::new(
        vec![nltk_resf::sem::Variable::new("x").unwrap()],
        vec![
            DrtExpression::from_string("man(x)").unwrap(),
            DrtExpression::from_string("walks(x)").unwrap(),
        ],
    )
    .into_expr();
    let d2 = DrtExpression::from_string("([y],[PRO(y), smiles(y)])").unwrap();
    let merged = d1.concat(d2).simplify().unwrap();
    let resolved = merged
        .resolve_anaphora()
        .unwrap()
        .eliminate_equality()
        .unwrap();
    let fol = resolved.fol().unwrap();

    let tab = TableauProver::new();
    let res = ResolutionProver::new();
    let goal = nltk_resf::sem::Expression::from_string("exists z.smiles(z)").unwrap();
    assert!(tab.prove(Some(&goal), std::slice::from_ref(&fol)).unwrap());
    assert!(res.prove(Some(&goal), std::slice::from_ref(&fol)).unwrap());

    // DiscourseTester via top-level facade.
    let disc_grammar = FeatureGrammar::from_string(
        r#"
% start S
S[SEM=<?subj(?vp)>] -> NP[SEM=?subj] VP[SEM=?vp]
NP[SEM=<?det(?n)>] -> Det[SEM=?det] N[SEM=?n]
Det[SEM=<\P Q.exists x.(P(x) & Q(x))>] -> 'A'
Det[SEM=<\P Q.all x.(P(x) -> Q(x))>] -> 'Every'
Det[SEM=<\P Q.(-exists x.(P(x) & Q(x)))>] -> 'No'
N[SEM=<\x.dog(x)>] -> 'dog'
N[SEM=<\x.animal(x)>] -> 'animal'
VP[SEM=<\x.bark(x)>] -> 'barks'
VP[SEM=<\x.animal(x)>] -> 'is' 'an' 'animal'
"#,
    )
    .unwrap();
    let cmd =
        Arc::new(nltk_resf::inference::discourse::CfgReadingCommand::from_grammar(disc_grammar));
    let mut dt = DiscourseTester::new(
        vec![
            "A dog barks".to_string(),
            "Every dog is an animal".to_string(),
        ],
        cmd,
        Arc::new(TableauProver::new()),
        None,
        Vec::new(),
    );
    assert_eq!(
        dt.check_consistency().unwrap(),
        vec![("d0".to_string(), true)]
    );
    let info = dt.check_informativeness("A animal barks").unwrap();
    assert!(!info[0].2);
    dt.add_sentence("No animal barks").unwrap();
    assert_eq!(
        dt.check_consistency().unwrap(),
        vec![("d0".to_string(), false)]
    );
}

#[test]
fn test_facade_cooper_glue_lfg_hole_relextract_and_nonmonotonic_e2e() {
    // CooperStore.
    let core = nltk_resf::sem::Expression::from_string("chase(z1, z2)").unwrap();
    let bo1 =
        nltk_resf::sem::Expression::from_string(r"bo(\P.all x.(girl(x) -> P(x)), z1)").unwrap();
    let bo2 =
        nltk_resf::sem::Expression::from_string(r"bo(\P.exists y.(dog(y) & P(y)), z2)").unwrap();
    let mut cs = CooperStore::new(core, vec![bo1, bo2]);
    assert_eq!(cs.s_retrieve().unwrap().len(), 2);

    // Glue + DrtGlue + LFG FStructure.
    let dg = DependencyGraph::from_conll(
        "every\tDT\t2\tSPEC\ngirl\tNN\t3\tSUBJ\nchases\tVB\t0\tROOT\na\tDT\t5\tSPEC\ndog\tNN\t3\tOBJ\n",
    )
    .unwrap();
    let lfg = nltk_resf::sem::FStructure::read_depgraph(&dg).unwrap();
    assert!(lfg.pretty_format(3).contains("pred 'chases'"));

    let semtype = r#"
ex_quant : (\P Q.exists x.(P(x) & Q(x)), ((super.v -o super.r) -o ((super.f -o super.var) -o super.var)))
univ_quant : (\P Q.all x.(P(x) -> Q(x)), ((super.v -o super.r) -o ((super.f -o super.var) -o super.var)))
NN : (\x.<word>(x), (v -o r)) : [spec]
VB : (\x y.<word>(x,y), (subj -o (obj -o f))) : [subj, obj]
"#;
    let glue = Glue::from_semtype_str(semtype).unwrap();
    assert_eq!(glue.depgraph_to_meaning(&dg).unwrap().len(), 2);

    let drt_semtype = r#"
ex_quant : (\P Q.(([x],[])+P(x)+Q(x)), ((super.v -o super.r) -o ((super.f -o super.var) -o super.var)))
univ_quant : (\P Q.([],[((([x],[])+P(x)) -> Q(x))]), ((super.v -o super.r) -o ((super.f -o super.var) -o super.var)))
NN : (\x.([],[<word>(x)]), (v -o r)) : [spec]
VB : (\x y.([],[<word>(x,y)]), (subj -o (obj -o f))) : [subj, obj]
"#;
    let drt_glue = DrtGlue::from_semtype_str(drt_semtype).unwrap();
    assert_eq!(drt_glue.depgraph_to_meaning(&dg).unwrap().len(), 2);

    // HoleSemantics.
    let usr = nltk_resf::sem::Expression::from_string(
        "EXISTS(l2,x,l3) & AND(l3,l1,h1) & LEQ(l,h1) & LEQ(l2,h) & PRED(l1,dog,x) & PRED(l,bark,x) & HOLE(h) & HOLE(h1) & LABEL(l) & LABEL(l1) & LABEL(l2) & LABEL(l3)",
    )
    .unwrap();
    let hs = nltk_resf::sem::HoleSemantics::new(&usr).unwrap();
    assert_eq!(hs.pluggings().unwrap().len(), 1);

    // Relation extraction.
    let tree = Tree::new(
        "DOCUMENT".to_string(),
        vec![
            TreeNode::Node(Tree::new(
                "ORGANIZATION".to_string(),
                vec![TreeNode::Leaf("WHYY".to_string())],
            )),
            TreeNode::Leaf("in".to_string()),
            TreeNode::Node(Tree::new(
                "LOCATION".to_string(),
                vec![TreeNode::Leaf("Philadelphia".to_string())],
            )),
            TreeNode::Leaf("now".to_string()),
            TreeNode::Node(Tree::new(
                "PERSON".to_string(),
                vec![TreeNode::Leaf("Ada".to_string())],
            )),
        ],
    );
    let pat = BoundedRegex::new(r".*\bin\b", RedosLimits::default()).unwrap();
    let rels = nltk_resf::sem::relextract::extract_rels(
        "ORG",
        "LOC",
        nltk_resf::sem::relextract::RelDoc::Tree(&tree),
        nltk_resf::sem::relextract::RelCorpus::Ieer,
        Some(&pat),
        10,
    )
    .unwrap();
    assert_eq!(rels.len(), 1);
    assert_eq!(
        nltk_resf::sem::relextract::clause(&rels[0], "IN"),
        "IN('whyy', 'philadelphia')"
    );

    // Nonmonotonic decorators.
    let base_prover: Arc<dyn Prover> = Arc::new(TableauProver::new());
    let stacked = nltk_resf::inference::ClosedDomainProver::new(Arc::new(
        nltk_resf::inference::UniqueNamesProver::new(Arc::new(
            nltk_resf::inference::ClosedWorldProver::new(base_prover),
        )),
    ));
    let p1 = nltk_resf::sem::Expression::from_string("see(Socrates, John)").unwrap();
    let p2 = nltk_resf::sem::Expression::from_string("see(John, Mary)").unwrap();
    let goal = nltk_resf::sem::Expression::from_string("-see(Socrates, Mary)").unwrap();
    assert!(stacked.prove(Some(&goal), &[p1, p2]).unwrap());
}

#[test]
fn test_facade_security_bounds_and_path_traversal_blocked() {
    // Path traversal blocked by SafeRoot in sem::util::read_sents_from_root.
    let tmp = std::env::temp_dir().join("nltk_facade_sem_safe_root");
    std::fs::create_dir_all(&tmp).unwrap();
    let root = SafeRoot::new(&tmp).unwrap();
    assert!(matches!(
        nltk_resf::sem::util::read_sents_from_root(&root, "../../etc/passwd"),
        Err(NltkError::SecurityViolation { .. })
    ));
    let _ = std::fs::remove_dir_all(&tmp);

    // Prover depth bound enforced cleanly as Domain error.
    let tight = nltk_resf::inference::SemanticsLimits::default()
        .with_max_prover_depth(20)
        .with_max_prover_steps(500);
    let prover = TableauProver::with_limits(tight).unwrap();
    let serial = nltk_resf::sem::Expression::from_string("all x.exists y.succ(x, y)").unwrap();
    let base = nltk_resf::sem::Expression::from_string("succ(a, a)").unwrap();
    let goal = nltk_resf::sem::Expression::from_string("loop(a)").unwrap();
    assert!(matches!(
        prover.prove(Some(&goal), &[serial, base]),
        Err(NltkError::Domain {
            module: "inference",
            ..
        })
    ));
}

#[test]
fn test_facade_real_nltk_data_conditional_e2e() {
    let Some(finder) = real_nltk_data_finder() else {
        return;
    };

    if finder.find("grammars/sample_grammars/hole.fcfg").is_ok() {
        let hole_readings = nltk_resf::sem::hole_readings_with_finder(
            "every girl chases a dog",
            "grammars/sample_grammars/hole.fcfg",
            &finder,
        )
        .unwrap();
        assert_eq!(hole_readings.len(), 2);
    }

    if finder
        .find("grammars/sample_grammars/valuation1.val")
        .is_ok()
        && finder.find("grammars/sample_grammars/sem2.fcfg").is_ok()
    {
        let val = finder
            .load_with(
                "grammars/sample_grammars/valuation1.val",
                &nltk_resf::sem::ValuationDecoder::default(),
            )
            .unwrap();
        let dom = val.domain();
        let model = Model::new(dom.clone(), val).unwrap();
        let assign = Assignment::empty(dom);
        let evals = nltk_resf::sem::evaluate_sents_with_finder(
            &["John sees Mary", "every boy chases a girl"],
            "grammars/sample_grammars/sem2.fcfg",
            &finder,
            &model,
            &assign,
            "SEM",
        )
        .unwrap();
        assert_eq!(evals[0][0].2, nltk_resf::sem::EvalValue::Bool(true));
        assert_eq!(evals[1][0].2, nltk_resf::sem::EvalValue::Bool(true));
    }
}
