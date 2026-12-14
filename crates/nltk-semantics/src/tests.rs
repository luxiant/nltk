#[cfg(test)]
mod suite {
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::PathBuf;
    use std::sync::Arc;

    use nltk_resf_core::dependency::DependencyGraph;
    use nltk_resf_core::featstruct::{FeatKey, FeatList, FeatStruct, FeatValue};
    use nltk_resf_core::grammar::FeatureGrammar;
    use nltk_resf_core::logic::{Expression, Variable};
    use nltk_resf_core::tree::{Tree, TreeNode};
    use nltk_resf_infra::data::DataFinder;
    use nltk_resf_infra::pathsec::SafeRoot;
    use nltk_resf_infra::redos::{BoundedRegex, RedosLimits};
    use nltk_resf_infra::{NltkError, Result};
    use nltk_resf_parse::chunk::{ChunkTree, IeerDocument};
    use nltk_resf_parse::parse::featurechart::FeatureEarleyChartParser;

    use crate::inference::api::{ModelBuilder, Prover};
    use crate::inference::discourse::{
        CfgReadingCommand, DiscourseTester, DrtGlueReadingCommand, Reading, load_fol,
    };
    use crate::inference::nonmonotonic::{
        ClosedDomainProver, ClosedWorldProver, UniqueNamesProver, get_domain,
    };
    use crate::inference::resolution::{
        Clause, ResolutionProver, clausify, most_general_unification,
    };
    use crate::inference::tableau::TableauProver;
    use crate::limits::{
        DEFAULT_MAX_AGENDA_SIZE, DEFAULT_MAX_ANAPHORA_OPERATIONS, DEFAULT_MAX_CLAUSES,
        DEFAULT_MAX_COOPER_READINGS, DEFAULT_MAX_DRS_DEPTH, DEFAULT_MAX_EVAL_DOMAIN_SIZE,
        DEFAULT_MAX_GLUE_PREMISES, DEFAULT_MAX_PROVER_DEPTH, DEFAULT_MAX_PROVER_STEPS,
        DEFAULT_MAX_SATISFY_OPERATIONS, DEFAULT_MAX_VALUATION_TUPLE_LEN, SemanticsLimits,
    };
    use crate::sem::cooper_storage::{CooperStore, parse_with_bindops_with_parser};
    use crate::sem::drt::{
        DRS, DrtExpression, DrtParser, resolve_anaphora, resolve_anaphora_with_limits,
    };
    use crate::sem::evaluate::{
        Assignment, EvalValue, Model, Valuation, ValuationDecoder, ValuationValue, arity, is_rel,
        max_binder_depth, read_valuation, read_valuation_with_limits, set2rel,
    };
    use crate::sem::glue::{DrtGlue, Glue, GlueDict, GlueFormula};
    use crate::sem::hole::{HoleSemantics, hole_readings_with_finder};
    use crate::sem::lfg::FStructure;
    use crate::sem::linearlogic::{BindingDict, LinearLogicExpression, LinearLogicParser};
    use crate::sem::relextract::{
        RelCorpus, RelDoc, class_abbrev, clause, extract_rels, list2sym, rtuple, semi_rel2reldict,
        tree2semi_rel,
    };
    use crate::sem::skolemize::skolemize;
    use crate::sem::util::{
        evaluate_sents_with_finder, evaluate_sents_with_grammar, interpret_sents_with_grammar,
        read_sents_from_root, read_sents_str, root_semrep,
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
            .parent()?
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
    fn test_semantics_limits_defaults_and_validation() {
        let limits = SemanticsLimits::default();
        assert_eq!(limits.max_eval_domain_size(), DEFAULT_MAX_EVAL_DOMAIN_SIZE);
        assert_eq!(limits.max_drs_depth(), DEFAULT_MAX_DRS_DEPTH);
        assert_eq!(limits.max_cooper_readings(), DEFAULT_MAX_COOPER_READINGS);
        assert_eq!(limits.max_glue_premises(), DEFAULT_MAX_GLUE_PREMISES);
        assert_eq!(limits.max_prover_depth(), DEFAULT_MAX_PROVER_DEPTH);
        assert_eq!(limits.max_prover_steps(), DEFAULT_MAX_PROVER_STEPS);
        assert_eq!(limits.max_clauses(), DEFAULT_MAX_CLAUSES);
        assert_eq!(limits.max_agenda_size(), DEFAULT_MAX_AGENDA_SIZE);
        assert_eq!(
            limits.max_satisfy_operations(),
            DEFAULT_MAX_SATISFY_OPERATIONS
        );
        assert_eq!(
            limits.max_valuation_tuple_len(),
            DEFAULT_MAX_VALUATION_TUPLE_LEN
        );
        assert_eq!(
            limits.max_anaphora_operations(),
            DEFAULT_MAX_ANAPHORA_OPERATIONS
        );
        assert!(limits.validate().is_ok());

        assert!(matches!(
            limits.with_max_eval_domain_size(0).validate(),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            limits.with_max_drs_depth(0).validate(),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            limits.with_max_cooper_readings(0).validate(),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            limits.with_max_glue_premises(0).validate(),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            limits.with_max_prover_depth(0).validate(),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            limits.with_max_prover_steps(0).validate(),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            limits.with_max_clauses(0).validate(),
            Err(NltkError::InvalidArgument { .. })
        ));
        assert!(matches!(
            limits.with_max_agenda_size(0).validate(),
            Err(NltkError::InvalidArgument { .. })
        ));
    }

    #[test]
    fn test_evaluate_valuation_assignment_model_and_three_valued_logic() {
        let val_str = r#"
# sample valuation
adam => b1
betty => g1
fido => d1
girl => {g1, g2}
boy => {b1, b2}
dog => {d1}
love => {(b1, g1), (b2, g2), (g1, b1), (g2, b1)}
empty => {}
"#;
        let mut val = read_valuation(val_str).unwrap();
        val.insert("P", ValuationValue::Bool(true)).unwrap();
        val.insert("R", ValuationValue::Bool(false)).unwrap();
        assert_eq!(arity(&set2rel(["g1", "g2"])), 1);
        assert_eq!(arity(&BTreeSet::new()), 0);
        assert!(is_rel(&set2rel(["a", "b"])).unwrap());

        let mut bad_rel = BTreeSet::new();
        bad_rel.insert(vec!["a".to_string()]);
        bad_rel.insert(vec!["a".to_string(), "b".to_string()]);
        assert!(matches!(
            is_rel(&bad_rel),
            Err(NltkError::Domain { module: "sem", .. })
        ));

        let dom = val.domain();
        let m = Model::new(dom.clone(), val).unwrap();
        let mut g = Assignment::new(dom.clone(), [("x", "b1"), ("y", "g2")]).unwrap();
        assert_eq!(g.to_string(), "g[b1/x][g2/y]");

        assert_eq!(
            m.evaluate("all x.(boy(x) -> -girl(x))", &g).unwrap(),
            EvalValue::Bool(true)
        );
        assert_eq!(
            m.evaluate("love(adam, betty)", &g).unwrap(),
            EvalValue::Bool(true)
        );
        assert_eq!(m.evaluate("walk(adam)", &g).unwrap(), EvalValue::Undefined);

        // Short-circuit three-valued Undefined semantics matching upstream Python NLTK.
        assert_eq!(
            m.evaluate("R & walk(adam)", &g).unwrap(),
            EvalValue::Bool(false)
        );
        assert_eq!(
            m.evaluate("P | walk(adam)", &g).unwrap(),
            EvalValue::Bool(true)
        );
        assert_eq!(
            m.evaluate("R -> walk(adam)", &g).unwrap(),
            EvalValue::Bool(true)
        );
        assert_eq!(
            m.evaluate("walk(adam) & R", &g).unwrap(),
            EvalValue::Undefined
        );
        assert_eq!(
            m.evaluate("P & walk(adam)", &g).unwrap(),
            EvalValue::Undefined
        );
        assert_eq!(m.evaluate("-walk(adam)", &g).unwrap(), EvalValue::Undefined);

        // Lambda characteristic function evaluation.
        let lam = m.evaluate(r"\x.girl(x)", &g).unwrap();
        let EvalValue::Func(map) = lam else {
            panic!("expected EvalValue::Func for lambda evaluation");
        };
        assert_eq!(map.get("g1"), Some(&EvalValue::Bool(true)));
        assert_eq!(map.get("b1"), Some(&EvalValue::Bool(false)));
        assert_eq!(
            m.evaluate(r"(\x.girl(x))(betty)", &g).unwrap(),
            EvalValue::Bool(true)
        );

        // Satisfiers.
        let open = Expression::from_string("girl(z)").unwrap();
        let sats = m
            .satisfiers(&open, &Variable::new("z").unwrap(), &g)
            .unwrap();
        assert_eq!(sats, BTreeSet::from(["g1".to_string(), "g2".to_string()]));

        g.purge(Some("x"));
        assert_eq!(g.get("x"), None);
        g.purge(None);
        assert!(g.bindings().is_empty());
    }

    #[test]
    fn test_evaluate_security_cve_12840_and_cve_12890() {
        // CVE-2026-12840: 9 nested quantifiers over a 10-element domain -> 10**9 > 1_000_000.
        let dom: BTreeSet<String> = "abcdefghij".chars().map(|c| c.to_string()).collect();
        let val = Valuation::new([("P", ValuationValue::Relation(set2rel(["a"])))]).unwrap();
        let model = Model::new(dom.clone(), val).unwrap();
        let g = Assignment::empty(dom);

        let safe_expr = Expression::from_string("all x0.all x1.(x0 = x0)").unwrap();
        assert_eq!(max_binder_depth(&safe_expr), 2);
        assert_eq!(
            model.satisfy(&safe_expr, &g).unwrap(),
            EvalValue::Bool(true)
        );

        let attack_formula =
            "all x0.all x1.all x2.all x3.all x4.all x5.all x6.all x7.all x8.(x0 = x0)";
        let attack_expr = Expression::from_string(attack_formula).unwrap();
        assert_eq!(max_binder_depth(&attack_expr), 9);
        assert!(matches!(
            model.satisfy(&attack_expr, &g),
            Err(NltkError::Domain { module: "sem", .. })
        ));

        // CVE-2026-12890: oversized tuple and unclosed tuple rejected linearly.
        let long_payload = "a".repeat(DEFAULT_MAX_VALUATION_TUPLE_LEN + 20);
        let oversized_val = format!("r => {{({long_payload}, b)}}");
        assert!(matches!(
            read_valuation(&oversized_val),
            Err(NltkError::Domain { module: "sem", .. })
        ));
        assert!(matches!(
            read_valuation_with_limits("r => {(a, b", &SemanticsLimits::default()),
            Err(NltkError::Domain { module: "sem", .. })
        ));

        // Domain size limit enforcement.
        let tight = SemanticsLimits::default().with_max_eval_domain_size(2);
        let big_dom: BTreeSet<String> = ["a", "b", "c"].into_iter().map(String::from).collect();
        assert!(matches!(
            Model::with_limits(big_dom, Valuation::default(), tight),
            Err(NltkError::Domain { module: "sem", .. })
        ));
    }

    #[test]
    fn test_cooper_storage_and_sem_util() {
        // Direct CooperStore construction for "every girl chases a dog".
        let core = Expression::from_string("chase(z1, z2)").unwrap();
        let bo1 = Expression::from_string(r"bo(\P.all x.(girl(x) -> P(x)), z1)").unwrap();
        let bo2 = Expression::from_string(r"bo(\P.exists y.(dog(y) & P(y)), z2)").unwrap();
        let mut store = CooperStore::new(core.clone(), vec![bo1.clone(), bo2.clone()]);
        let readings = store.s_retrieve().unwrap();
        assert_eq!(readings.len(), 2);
        assert_ne!(readings[0], readings[1]);

        // FeatStruct-based CooperStore extraction.
        let mut fs = FeatStruct::new_dict();
        fs.insert_feature(FeatKey::name("CORE"), FeatValue::Expression(core))
            .unwrap();
        let mut list_fs = FeatList::new();
        list_fs.push(FeatValue::Expression(bo1.clone())).unwrap();
        list_fs.push(FeatValue::Expression(bo2.clone())).unwrap();
        fs.insert_substruct(FeatKey::name("STORE"), list_fs.as_featstruct())
            .unwrap();
        let mut from_fs = CooperStore::from_featstruct(&fs).unwrap();
        assert_eq!(from_fs.s_retrieve().unwrap().len(), 2);

        // Limit enforcement on n! permutations.
        let tight = SemanticsLimits::default().with_max_cooper_readings(5);
        let mut too_many = CooperStore::new(
            Expression::from_string("walk(z1)").unwrap(),
            vec![bo1.clone(), bo2.clone(), bo1],
        );
        assert!(matches!(
            too_many.s_retrieve_with_limits(&tight),
            Err(NltkError::Domain { module: "sem", .. })
        ));

        // parse_with_bindops_with_parser + sem::util pipeline.
        let fg = FeatureGrammar::from_string(
            r#"
% start S
S[SEM=<?vp(?subj)>] -> NP[SEM=?subj] VP[SEM=?vp]
NP[SEM=<@x>] -> 'someone'
VP[SEM=<\x.walk(x)>] -> 'walks'
"#,
        )
        .unwrap();
        let parser = FeatureEarleyChartParser::new(fg.clone());
        let trees = parse_with_bindops_with_parser("someone walks", &parser).unwrap();
        assert_eq!(trees.len(), 1);
        let sem_expr = root_semrep(&trees[0], "SEM").unwrap();
        assert!(sem_expr.to_string().starts_with("walk("));

        // sem::util interpret & evaluate + GHSA-8mgp-746c-j5xp SafeRoot path containment.
        let g2 = FeatureGrammar::from_string(
            r#"
% start S
S[SEM=<?subj(?vp)>] -> NP[SEM=?subj] VP[SEM=?vp]
NP[SEM=<\P.P(mary)>] -> 'Mary'
VP[SEM=<\x.walk(x)>] -> 'walks'
"#,
        )
        .unwrap();
        let interps = interpret_sents_with_grammar(&["Mary walks"], g2.clone(), "SEM").unwrap();
        assert_eq!(
            interps[0][0].1,
            Expression::from_string("walk(mary)").unwrap()
        );

        let val = read_valuation("mary => g1\nwalk => {g1}").unwrap();
        let dom = val.domain();
        let model = Model::new(dom.clone(), val).unwrap();
        let assign = Assignment::empty(dom);
        let evals =
            evaluate_sents_with_grammar(&["Mary walks"], g2, &model, &assign, "SEM").unwrap();
        assert_eq!(evals[0][0].2, EvalValue::Bool(true));

        assert_eq!(
            read_sents_str("# comment\nhello world\n\nfoo bar\n"),
            vec!["hello world".to_string(), "foo bar".to_string()]
        );

        let tmp = std::env::temp_dir().join("nltk_sem_util_safe_root_test");
        std::fs::create_dir_all(&tmp).unwrap();
        let inside = tmp.join("sents.txt");
        std::fs::write(&inside, "a dog barks\n# ignored\n").unwrap();
        let safe_root = SafeRoot::new(&tmp).unwrap();
        assert_eq!(
            read_sents_from_root(&safe_root, "sents.txt").unwrap(),
            vec!["a dog barks".to_string()]
        );
        assert!(matches!(
            read_sents_from_root(&safe_root, "../etc/passwd"),
            Err(NltkError::SecurityViolation { .. })
        ));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_drt_parse_merge_fol_anaphora_pretty_and_cve_12873() {
        let drs1 = DrtExpression::from_string("([x],[man(x), walk(x)])").unwrap();
        let drs2 = DrtExpression::from_string("([y],[woman(y), stop(y)])").unwrap();
        let merged = drs1.clone().concat(drs2.clone()).simplify().unwrap();
        assert_eq!(
            merged.to_string(),
            "([x,y],[man(x), walk(x), woman(y), stop(y)])"
        );

        // DRS constructor + alpha-equivalence.
        let built = DRS::new(
            vec![Variable::new("z").unwrap()],
            vec![DrtExpression::from_string("man(z)").unwrap()],
        )
        .into_expr();
        assert_eq!(
            built,
            DrtExpression::from_string("DRS([x][man(x)])").unwrap()
        );

        // FOL translation.
        let fol1 = DrtExpression::from_string("([x],[man(x), walks(x)])")
            .unwrap()
            .fol()
            .unwrap();
        assert_eq!(
            fol1,
            Expression::from_string("exists x.(man(x) & walks(x))").unwrap()
        );
        let fol2 = DrtExpression::from_string("([],[(([x],[man(x)]) -> ([],[walks(x)]))])")
            .unwrap()
            .fol()
            .unwrap();
        assert_eq!(
            fol2,
            Expression::from_string("all x.(man(x) -> walks(x))").unwrap()
        );

        // Anaphora resolution golden parity.
        let anaph = DrtExpression::from_string("([x,y,z],[dog(x), cat(y), walks(z), PRO(z)])")
            .unwrap()
            .resolve_anaphora()
            .unwrap();
        assert_eq!(
            anaph.to_string(),
            "([x,y,z],[dog(x), cat(y), walks(z), (z = [x,y])])"
        );
        let single = DrtExpression::from_string("(([x,y],[]) + ([],[PRO(x)]))")
            .unwrap()
            .resolve_anaphora()
            .unwrap()
            .simplify()
            .unwrap();
        assert_eq!(single.to_string(), "([x,y],[(x = y)])");
        assert!(matches!(
            resolve_anaphora(&DrtExpression::from_string("([x],[walks(x), PRO(x)])").unwrap()),
            Err(NltkError::Domain { module: "sem", .. })
        ));

        // CVE-2026-12873: quadratic anaphora budget refused cleanly.
        let refs = (0..40)
            .map(|i| format!("x{i}"))
            .collect::<Vec<_>>()
            .join(",");
        let conds = (0..40)
            .map(|i| format!("PRO(x{i})"))
            .collect::<Vec<_>>()
            .join(",");
        let big_drs = DrtExpression::from_string(&format!("([{refs}],[{conds}])")).unwrap();
        let tight = SemanticsLimits::default().with_max_anaphora_operations(500);
        assert!(matches!(
            resolve_anaphora_with_limits(&big_drs, &tight),
            Err(NltkError::Domain { module: "sem", .. })
        ));

        // Pretty-format ASCII box contains border and referents/conditions.
        let box_str = drs1.pretty_format();
        assert!(box_str.contains("| x"));
        assert!(box_str.contains("| man(x)"));
        assert!(box_str.contains("| walk(x)"));

        // Depth limit check.
        let deep = "(".repeat(25) + "([x],[p(x)])" + &")".repeat(25);
        let shallow_parser =
            DrtParser::with_limits(SemanticsLimits::default().with_max_drs_depth(5));
        assert!(matches!(
            shallow_parser.parse(&deep),
            Err(NltkError::Domain { module: "sem", .. })
        ));
    }

    #[test]
    fn test_linear_logic_glue_drt_glue_and_lfg() {
        let parser = LinearLogicParser::new();
        let e = parser.parse("((g -o G) -o G)((g -o f))").unwrap();
        assert_eq!(e.simplify(None).unwrap().to_string(), "f");

        let mut bd = BindingDict::new();
        bd.bind("F", LinearLogicExpression::constant("f")).unwrap();
        bd.bind("G", LinearLogicExpression::variable("F")).unwrap();
        assert_eq!(
            bd.resolve("G").unwrap(),
            Some(LinearLogicExpression::constant("f"))
        );
        assert!(bd.bind("F", LinearLogicExpression::constant("g")).is_err());

        // Manual GlueFormula application: "John walks".
        let john = GlueFormula::from_strings("John", "g", None).unwrap();
        let walks = GlueFormula::from_strings(r"\x.walks(x)", "(g -o f)", None).unwrap();
        let combined = walks.applyto(&john).unwrap().simplify().unwrap();
        assert_eq!(
            combined.meaning,
            Expression::from_string("walks(John)").unwrap()
        );
        assert_eq!(combined.glue.to_string(), "f");

        // GlueDict + DependencyGraph -> FOL & DRT Glue + LFG FStructure.
        let dg = DependencyGraph::from_conll(
        "every\tDT\t2\tSPEC\ngirl\tNN\t3\tSUBJ\nchases\tVB\t0\tROOT\na\tDT\t5\tSPEC\ndog\tNN\t3\tOBJ\n",
    )
    .unwrap();
        let fstruct = FStructure::read_depgraph(&dg).unwrap();
        assert_eq!(fstruct.pred, Some(("chases".to_string(), "VB".to_string())));
        assert!(fstruct.contains_key("subj"));
        assert!(fstruct.contains_key("obj"));
        let roundtrip_dg = fstruct.to_depgraph().unwrap();
        assert_eq!(roundtrip_dg.root().unwrap().word.as_deref(), Some("chases"));

        let semtype_fol = r#"
ex_quant : (\P Q.exists x.(P(x) & Q(x)), ((super.v -o super.r) -o ((super.f -o super.var) -o super.var)))
univ_quant : (\P Q.all x.(P(x) -> Q(x)), ((super.v -o super.r) -o ((super.f -o super.var) -o super.var)))
NN : (\x.<word>(x), (v -o r)) : [spec]
VB : (\x y.<word>(x,y), (subj -o (obj -o f))) : [subj, obj]
"#;
        let glue = Glue::from_semtype_str(semtype_fol)
            .unwrap()
            .with_remove_duplicates(true);
        let readings = glue.depgraph_to_meaning(&dg).unwrap();
        assert_eq!(readings.len(), 2);

        let semtype_drt = r#"
ex_quant : (\P Q.(([x],[])+P(x)+Q(x)), ((super.v -o super.r) -o ((super.f -o super.var) -o super.var)))
univ_quant : (\P Q.([],[((([x],[])+P(x)) -> Q(x))]), ((super.v -o super.r) -o ((super.f -o super.var) -o super.var)))
NN : (\x.([],[<word>(x)]), (v -o r)) : [spec]
VB : (\x y.([],[<word>(x,y)]), (subj -o (obj -o f))) : [subj, obj]
"#;
        let drt_glue = DrtGlue::from_semtype_str(semtype_drt).unwrap();
        let drt_readings = drt_glue.depgraph_to_meaning(&dg).unwrap();
        assert_eq!(drt_readings.len(), 2);
    }

    #[test]
    fn test_relextract_linear_extraction_and_control_escaping() {
        assert_eq!(list2sym(&["A", "&amp;", "B."]), "a_&_b");
        assert_eq!(class_abbrev("ORGANIZATION"), "ORG");
        assert_eq!(class_abbrev("CUSTOM"), "CUSTOM");

        let chunk_tree: ChunkTree = Tree::new(
            "S".to_string(),
            vec![
                TreeNode::Leaf(("the".to_string(), "DT".to_string())),
                TreeNode::Node(Tree::new(
                    "ORGANIZATION".to_string(),
                    vec![TreeNode::Leaf((
                        "Acme\x1b]0;bad".to_string(),
                        "NNP".to_string(),
                    ))],
                )),
                TreeNode::Leaf(("in".to_string(), "IN".to_string())),
                TreeNode::Node(Tree::new(
                    "LOCATION".to_string(),
                    vec![TreeNode::Leaf(("Rome\nNew".to_string(), "NNP".to_string()))],
                )),
                TreeNode::Leaf(("yesterday".to_string(), "NN".to_string())),
                TreeNode::Node(Tree::new(
                    "PERSON".to_string(),
                    vec![TreeNode::Leaf(("Ann".to_string(), "NNP".to_string()))],
                )),
            ],
        );

        let pairs = tree2semi_rel(&chunk_tree);
        assert_eq!(pairs.len(), 3);
        let reldicts = semi_rel2reldict(&pairs, 5);
        assert_eq!(reldicts.len(), 1);
        assert_eq!(reldicts[0].untagged_filler, "in");

        let pat = BoundedRegex::new(r".*\bin\b", RedosLimits::default()).unwrap();
        let extracted = extract_rels(
            "ORG",
            "LOC",
            RelDoc::Chunk(&chunk_tree),
            RelCorpus::Ace,
            Some(&pat),
            10,
        )
        .unwrap();
        assert_eq!(extracted.len(), 1);

        let rt = rtuple(&extracted[0], true, true);
        let cl = clause(&extracted[0], "IN");
        assert!(!rt.contains('\x1b') && !rt.contains('\n') && !rt.contains('\r'));
        assert!(!cl.contains('\x1b') && !cl.contains('\n') && !cl.contains('\r'));

        // IEER document extraction.
        let ieer_doc = IeerDocument {
            docno: Some("DOC1".to_string()),
            doctype: None,
            date_time: None,
            headline: None,
            text: Tree::new(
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
                    TreeNode::Leaf("today".to_string()),
                    TreeNode::Node(Tree::new(
                        "PERSON".to_string(),
                        vec![TreeNode::Leaf("Smith".to_string())],
                    )),
                ],
            ),
        };
        let ieer_rels = extract_rels(
            "ORG",
            "LOC",
            RelDoc::Ieer(&ieer_doc),
            RelCorpus::Ieer,
            Some(&pat),
            10,
        )
        .unwrap();
        assert_eq!(ieer_rels.len(), 1);
        assert_eq!(
            rtuple(&ieer_rels[0], false, false),
            "[ORG: 'WHYY'] 'in' [LOC: 'Philadelphia']"
        );
    }

    #[test]
    fn test_skolemize_and_hole_semantics_inline() {
        let expr = Expression::from_string("all x.exists y.love(x, y)").unwrap();
        let sk = skolemize(&expr).unwrap();
        assert!(sk.to_string().contains("F1("));

        // Inline minimal hole semantics USR for "a dog barks":
        let usr = Expression::from_string(
        "EXISTS(l2,x,l3) & AND(l3,l1,h1) & LEQ(l,h1) & LEQ(l2,h) & PRED(l1,dog,x) & PRED(l,bark,x) & HOLE(h) & HOLE(h1) & LABEL(l) & LABEL(l1) & LABEL(l2) & LABEL(l3)",
    )
    .unwrap();
        let hs = HoleSemantics::new(&usr).unwrap();
        let pluggings = hs.pluggings().unwrap();
        assert_eq!(pluggings.len(), 1);
        let formula = hs.formula_tree(&pluggings[0]).unwrap();
        assert_eq!(
            formula,
            Expression::from_string("exists x.(dog(x) & bark(x))").unwrap()
        );
    }

    #[test]
    fn test_tableau_and_resolution_provers_soundness_and_security() {
        let tab = TableauProver::new();
        let res = ResolutionProver::new();

        let p1 = Expression::from_string("all x.(man(x) -> mortal(x))").unwrap();
        let p2 = Expression::from_string("man(Socrates)").unwrap();
        let goal = Expression::from_string("mortal(Socrates)").unwrap();

        assert!(tab.prove(Some(&goal), &[p1.clone(), p2.clone()]).unwrap());
        let res_proof = res.prove_with_trace(Some(&goal), &[p1, p2]).unwrap();
        assert!(res_proof.proved);
        assert!(res_proof.trace.contains("{}"));

        // Higher-order tableau example.
        let ho_p = Expression::from_string("believe(j, (-lie(b) & -cheat(b)))").unwrap();
        let ho_g = Expression::from_string("believe(j, -lie(b))").unwrap();
        assert!(tab.prove(Some(&ho_g), &[ho_p]).unwrap());

        // Equality transitivity in TableauProver.
        let eq_p = Expression::from_string("((x = y) & ((y = z) & (z = w)))").unwrap();
        let eq_g = Expression::from_string("(x = w)").unwrap();
        assert!(tab.prove(Some(&eq_g), &[eq_p]).unwrap());

        // Issue #2699 soundness regression for ResolutionProver.
        let bicond =
            Expression::from_string("all x.all y.(parentof(y,x) <-> childof(x,y))").unwrap();
        let unrelated = Expression::from_string("foo(Bar)").unwrap();
        assert!(!res.prove(Some(&unrelated), &[bicond]).unwrap());

        let c1 = Clause::new(vec![
            Expression::from_string("P(Adam)").unwrap(),
            Expression::from_string("Q(Adam)").unwrap(),
        ]);
        let c2 = Clause::new(vec![
            Expression::from_string("-P(Adam)").unwrap(),
            Expression::from_string("-Q(Adam)").unwrap(),
        ]);
        let resolvents = c1.unify(&c2).unwrap();
        assert!(!resolvents.is_empty());
        assert!(resolvents.iter().all(|c| !c.is_empty()));

        // Factoring still produces empty clause.
        let f1 = Clause::new(vec![
            Expression::from_string("P(x)").unwrap(),
            Expression::from_string("P(y)").unwrap(),
        ]);
        let f2 = Clause::new(vec![
            Expression::from_string("-P(u)").unwrap(),
            Expression::from_string("-P(v)").unwrap(),
        ]);
        assert_eq!(f1.unify(&f2).unwrap(), vec![Clause::new(vec![])]);

        // MGU and clausify checks.
        let mgu = most_general_unification(
            &Expression::from_string("P(x, B)").unwrap(),
            &Expression::from_string("P(A, y)").unwrap(),
            None,
        )
        .unwrap();
        assert_eq!(mgu.len(), 2);
        assert!(
            !clausify(&Expression::from_string("man(x) -> mortal(x)").unwrap())
                .unwrap()
                .is_empty()
        );

        // CWE-674/CWE-400 security: infinite tableau terminated deterministically by SemanticsLimits.
        let tight_tab = TableauProver::with_limits(
            SemanticsLimits::default()
                .with_max_prover_depth(25)
                .with_max_prover_steps(500),
        )
        .unwrap();
        let serial = Expression::from_string("all x.exists y.succ(x, y)").unwrap();
        let base = Expression::from_string("succ(a, a)").unwrap();
        let unprovable = Expression::from_string("loop(a)").unwrap();
        assert!(matches!(
            tight_tab.prove(Some(&unprovable), &[serial, base]),
            Err(NltkError::Domain {
                module: "inference",
                ..
            })
        ));

        // CWE-400 security: transitive closure chain in ResolutionProver terminated cleanly.
        let tight_res = ResolutionProver::with_limits(
            SemanticsLimits::default()
                .with_max_clauses(60)
                .with_max_prover_steps(2_000),
        )
        .unwrap();
        let mut chain = vec![
            Expression::from_string("all x.all y.all z.((R(x,y) & R(y,z)) -> R(x,z))").unwrap(),
        ];
        for k in 0..25 {
            chain.push(Expression::from_string(&format!("R(n{k}, n{})", k + 1)).unwrap());
        }
        assert!(matches!(
            tight_res.prove(Some(&Expression::from_string("G(z)").unwrap()), &chain),
            Err(NltkError::Domain {
                module: "inference",
                ..
            })
        ));
    }

    struct StubModelBuilder {
        always_find: bool,
    }

    impl ModelBuilder for StubModelBuilder {
        fn build_model(
            &self,
            _goal: Option<&Expression>,
            _assumptions: &[Expression],
        ) -> Result<Option<Valuation>> {
            if self.always_find {
                Ok(Some(Valuation::default()))
            } else {
                Ok(None)
            }
        }
    }

    #[test]
    fn test_discourse_tester_and_nonmonotonic_provers() {
        let grammar = FeatureGrammar::from_string(
            r#"
% start S
S[SEM=<?subj(?vp)>] -> NP[SEM=?subj] VP[SEM=?vp]
NP[SEM=<?det(?n)>] -> Det[SEM=?det] N[SEM=?n]
Det[SEM=<\P Q.exists x.(P(x) & Q(x))>] -> 'A' | 'a'
Det[SEM=<\P Q.all x.(P(x) -> Q(x))>] -> 'Every' | 'every'
Det[SEM=<\P Q.(-exists x.(P(x) & Q(x)))>] -> 'No' | 'no'
N[SEM=<\x.student(x)>] -> 'student'
N[SEM=<\x.person(x)>] -> 'person'
VP[SEM=<\x.dance(x)>] -> 'dances'
VP[SEM=<\x.person(x)>] -> 'is' 'a' 'person'
"#,
        )
        .unwrap();
        let cmd = Arc::new(CfgReadingCommand::from_grammar(grammar));
        let prover: Arc<dyn Prover> = Arc::new(TableauProver::new());

        // Option A: model_builder = None falls back to refutation proving via TableauProver.
        let mut dt = DiscourseTester::new(
            vec![
                "A student dances".to_string(),
                "Every student is a person".to_string(),
            ],
            cmd.clone(),
            prover.clone(),
            None,
            Vec::new(),
        );
        let cons_before = dt.check_consistency().unwrap();
        assert_eq!(cons_before, vec![("d0".to_string(), true)]);

        // Informativeness: "A person dances" is entailed -> NOT informative (false).
        let info = dt.check_informativeness("A person dances").unwrap();
        assert_eq!(info.len(), 1);
        assert!(!info[0].2);

        // Adding "No person dances" makes the discourse inconsistent!
        dt.add_sentence("No person dances").unwrap();
        let cons_after = dt.check_consistency().unwrap();
        assert_eq!(cons_after, vec![("d0".to_string(), false)]);
        assert!(dt.filtered_threads().unwrap().is_empty());

        // Retracting restores consistency.
        assert!(dt.retract_sentence("No person dances").unwrap());
        assert_eq!(
            dt.check_consistency().unwrap(),
            vec![("d0".to_string(), true)]
        );

        // Explicit ModelBuilder overrides prover fallback.
        let mut dt_mb = DiscourseTester::new(
            vec!["A student dances".to_string()],
            cmd,
            prover.clone(),
            Some(Arc::new(StubModelBuilder { always_find: false })),
            Vec::new(),
        );
        assert_eq!(
            dt_mb.check_consistency().unwrap(),
            vec![("d0".to_string(), false)]
        );

        // DrtGlueReadingCommand end-to-end check.
        let semtype_drt = r#"
ex_quant : (\P Q.(([x],[])+P(x)+Q(x)), ((super.v -o super.r) -o ((super.f -o super.var) -o super.var)))
NN : (\x.([],[<word>(x)]), (v -o r)) : [spec]
PRP : (\Q.(([x],[PRO(x)])+Q(x)), ((f -o Var) -o Var))
VB : (\x.([],[<word>(x)]), (subj -o f)) : [subj]
"#;
        let drt_glue = DrtGlue::from_semtype_str(semtype_drt).unwrap();
        let dg_map: BTreeMap<String, DependencyGraph> = [
            (
                "a dog barks".to_string(),
                DependencyGraph::from_conll(
                    "a\tDT\t2\tSPEC\ndog\tNN\t3\tSUBJ\nbarks\tVB\t0\tROOT\n",
                )
                .unwrap(),
            ),
            (
                "he runs".to_string(),
                DependencyGraph::from_conll("he\tPRP\t2\tSUBJ\nruns\tVB\t0\tROOT\n").unwrap(),
            ),
        ]
        .into_iter()
        .collect();
        let dep_fn = Arc::new(move |tokens: &[&str]| -> Result<Vec<DependencyGraph>> {
            let key = tokens.join(" ");
            Ok(dg_map.get(&key).cloned().into_iter().collect())
        });
        let drt_cmd = Arc::new(DrtGlueReadingCommand::new(drt_glue, dep_fn));
        let mut drt_dt = DiscourseTester::new(
            vec!["a dog barks".to_string(), "he runs".to_string()],
            drt_cmd,
            prover.clone(),
            None,
            Vec::new(),
        );
        let drt_cons = drt_dt.check_consistency().unwrap();
        assert_eq!(drt_cons, vec![("d0".to_string(), true)]);
        let expanded = drt_dt.expand_threads("d0").unwrap();
        assert_eq!(expanded.len(), 2);
        assert!(matches!(expanded[0].1, Reading::Drt(_)));

        // Nonmonotonic provers: ClosedDomain, UniqueNames, ClosedWorld.
        let p1 = Expression::from_string("exists x.walk(x)").unwrap();
        let p2 = Expression::from_string("man(Socrates)").unwrap();
        let g_soc = Expression::from_string("walk(Socrates)").unwrap();
        assert!(
            !prover
                .prove(Some(&g_soc), &[p1.clone(), p2.clone()])
                .unwrap()
        );
        let cdp = ClosedDomainProver::new(prover.clone());
        assert!(cdp.prove(Some(&g_soc), &[p1, p2]).unwrap());

        let unp = UniqueNamesProver::new(prover.clone());
        let u1 = Expression::from_string("man(Socrates)").unwrap();
        let u2 = Expression::from_string("man(Bill)").unwrap();
        let ug = Expression::from_string("exists x.exists y.(x != y)").unwrap();
        assert!(unp.prove(Some(&ug), &[u1, u2]).unwrap());

        let cwp = ClosedWorldProver::new(prover.clone());
        let cw1 = Expression::from_string("walk(Socrates)").unwrap();
        let cw2 = Expression::from_string("(Socrates != Bill)").unwrap();
        let cwg = Expression::from_string("-walk(Bill)").unwrap();
        assert!(cwp.prove(Some(&cwg), &[cw1, cw2]).unwrap());

        // Combined decorator stack: ClosedDomain(UniqueNames(ClosedWorld(Tableau))).
        let see1 = Expression::from_string("see(Socrates, John)").unwrap();
        let see2 = Expression::from_string("see(John, Mary)").unwrap();
        let see_g = Expression::from_string("-see(Socrates, Mary)").unwrap();
        assert_eq!(
            get_domain(Some(&see_g), &[see1.clone(), see2.clone()]).len(),
            3
        );
        let stacked = ClosedDomainProver::new(Arc::new(UniqueNamesProver::new(Arc::new(
            ClosedWorldProver::new(prover),
        ))));
        assert!(stacked.prove(Some(&see_g), &[see1, see2]).unwrap());

        // load_fol helper.
        let fols = load_fol("# comment\nman(Socrates)\n\nall x.(man(x) -> mortal(x))\n").unwrap();
        assert_eq!(fols.len(), 2);
    }

    #[test]
    fn test_real_nltk_data_semantics_parity() {
        let Some(finder) = real_nltk_data_finder() else {
            return;
        };

        // 1. valuation1.val via ValuationDecoder + sem2.fcfg via evaluate_sents_with_finder.
        if finder
            .find("grammars/sample_grammars/valuation1.val")
            .is_ok()
            && finder.find("grammars/sample_grammars/sem2.fcfg").is_ok()
        {
            let val = finder
                .load_with(
                    "grammars/sample_grammars/valuation1.val",
                    &ValuationDecoder::default(),
                )
                .unwrap();
            assert_eq!(
                val.get("john"),
                Some(&ValuationValue::Individual("b1".to_string()))
            );
            let dom = val.domain();
            let model = Model::new(dom.clone(), val).unwrap();
            let assign = Assignment::empty(dom);
            let evals = evaluate_sents_with_finder(
                &["Mary walks", "John walks", "every girl chases a dog"],
                "grammars/sample_grammars/sem2.fcfg",
                &finder,
                &model,
                &assign,
                "SEM",
            )
            .unwrap();
            assert_eq!(evals[0][0].2, EvalValue::Bool(false));
            assert_eq!(evals[1][0].2, EvalValue::Bool(true));
            assert_eq!(evals[2][0].2, EvalValue::Bool(true));
        }

        // 2. Real glue.semtype and drt_glue.semtype loading.
        if finder.find("grammars/sample_grammars/glue.semtype").is_ok()
            && finder
                .find("grammars/sample_grammars/drt_glue.semtype")
                .is_ok()
        {
            let glue_dict =
                GlueDict::load_with_finder(&finder, "grammars/sample_grammars/glue.semtype")
                    .unwrap();
            assert!(glue_dict.contains_key("VB"));
            assert!(glue_dict.contains_key("NN"));
            let drt_dict =
                GlueDict::load_with_finder(&finder, "grammars/sample_grammars/drt_glue.semtype")
                    .unwrap();
            assert!(drt_dict.contains_key("VB"));
        }

        // 3. Real hole.fcfg readings parity.
        if finder.find("grammars/sample_grammars/hole.fcfg").is_ok() {
            let hole_r1 = hole_readings_with_finder(
                "a dog barks",
                "grammars/sample_grammars/hole.fcfg",
                &finder,
            )
            .unwrap();
            assert_eq!(hole_r1.len(), 1);
            let hole_r2 = hole_readings_with_finder(
                "every girl chases a dog",
                "grammars/sample_grammars/hole.fcfg",
                &finder,
            )
            .unwrap();
            assert_eq!(hole_r2.len(), 2);
        }

        // 4. Real discourse.fcfg + background.fol with DiscourseTester.
        if finder.find("grammars/book_grammars/discourse.fcfg").is_ok()
            && finder.find("grammars/book_grammars/background.fol").is_ok()
        {
            let cfg_cmd = Arc::new(
                CfgReadingCommand::load_with_finder(
                    &finder,
                    "grammars/book_grammars/discourse.fcfg",
                )
                .unwrap(),
            );
            let bg_text = finder
                .load_text("grammars/book_grammars/background.fol")
                .unwrap();
            let bg = load_fol(&bg_text).unwrap();
            assert!(!bg.is_empty());
            let mut dt = DiscourseTester::new(
                vec!["A boxer walks".to_string()],
                cfg_cmd,
                Arc::new(TableauProver::new()),
                None,
                bg,
            );
            let readings = dt.readings().unwrap();
            assert_eq!(readings.get("s0").map(BTreeMap::len), Some(2));
        }
    }

    #[test]
    fn test_resolution_find_answers_and_valuation_decoder_utf8() {
        use nltk_resf_infra::data::ResourceDecoder;

        let res = ResolutionProver::new();
        let p1 = Expression::from_string("man(Socrates)").unwrap();
        let p2 = Expression::from_string("all x.(man(x) -> ANSWER(x))").unwrap();
        let answers = res.find_answers(None, &[p1, p2]).unwrap();
        assert!(answers.contains(&Expression::from_string("Socrates").unwrap()));

        let decoder = ValuationDecoder::default();
        let bad_utf8: &[u8] = &[0xFF, 0xFE, 0x00];
        assert!(matches!(
            decoder.decode(bad_utf8, "bad.val"),
            Err(NltkError::Serialization { .. })
        ));
    }

    #[test]
    fn test_drt_proposition_eliminate_equality_and_alpha_convert() {
        let prop = DrtExpression::from_string("p:([x],[man(x)])").unwrap();
        assert_eq!(prop.to_string(), "prop(p, ([x],[man(x)]))");
        assert_eq!(
            prop.fol().unwrap(),
            Expression::from_string("exists x.man(x)").unwrap()
        );

        let eq_drs = DrtExpression::from_string("([x,y],[(x = y), walk(y)])").unwrap();
        let elim = eq_drs.eliminate_equality().unwrap();
        assert_eq!(elim.to_string(), "([x],[walk(x)])");

        let lam = DrtExpression::from_string(r"\x.([],[P(x)])").unwrap();
        let converted = lam.alpha_convert(Variable::new("z").unwrap()).unwrap();
        assert_eq!(lam, converted);
        assert_eq!(converted.to_string(), r"\z.([],[P(z)])");
    }

    #[test]
    fn test_glue_limits_and_multithreaded_determinism() {
        // Enforce max_glue_premises cleanly.
        let tight = SemanticsLimits::default().with_max_glue_premises(1);
        let glue = Glue::from_semtype_str(
            "NN : (\\x.<word>(x), (v -o r))\nVB : (\\x.<word>(x), (subj -o f)) : [subj]\n",
        )
        .unwrap()
        .with_limits(tight)
        .unwrap();
        let f1 = GlueFormula::from_strings("John", "g", None).unwrap();
        let f2 = GlueFormula::from_strings(r"\x.walks(x)", "(g -o f)", None).unwrap();
        assert!(matches!(
            glue.gfl_to_compiled(&[f1, f2]),
            Err(NltkError::Domain { module: "sem", .. })
        ));

        // Concurrent proofs across threads must produce identical deterministic traces.
        let p1 = Expression::from_string("all x.(man(x) -> mortal(x))").unwrap();
        let p2 = Expression::from_string("man(Socrates)").unwrap();
        let goal = Expression::from_string("mortal(Socrates)").unwrap();
        let expected = ResolutionProver::new()
            .prove_with_trace(Some(&goal), &[p1.clone(), p2.clone()])
            .unwrap();

        std::thread::scope(|s| {
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    let p1 = p1.clone();
                    let p2 = p2.clone();
                    let goal = goal.clone();
                    s.spawn(move || {
                        ResolutionProver::new()
                            .prove_with_trace(Some(&goal), &[p1, p2])
                            .unwrap()
                    })
                })
                .collect();
            for h in handles {
                assert_eq!(h.join().unwrap(), expected);
            }
        });
    }
}
