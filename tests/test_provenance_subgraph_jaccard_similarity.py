import unittest

from app.metrics.provenance_subgraph_jaccard_similarity.metric import (
    build_ps_cypher,
    extract_match_cypher,
    get_ps_cypher,
    jaccard_similarity,
    provenance_subgraph_jaccard_similarity_result,
    split_by_union,
)


class FakeQueryRunner:
    def __init__(self, rows_by_alias=None, error=None):
        self.rows_by_alias = rows_by_alias or {}
        self.error = error
        self.calls = []

    def run_query(self, query, timeout=None):
        self.calls.append((query, timeout))
        if self.error:
            raise self.error
        if "node_id1" in query:
            return [{"node_id1": value} for value in self.rows_by_alias.get("node_id1", [])]
        if "node_id2" in query:
            return [{"node_id2": value} for value in self.rows_by_alias.get("node_id2", [])]
        return []


class ProvenanceJaccardMathTests(unittest.TestCase):
    def test_jaccard_partial_overlap(self):
        self.assertEqual(jaccard_similarity({1, 2}, {2, 3}), 1 / 3)

    def test_jaccard_empty_empty_is_perfect_agreement(self):
        self.assertEqual(jaccard_similarity(set(), set()), 1.0)


class ProvenanceCypherRewriteTests(unittest.TestCase):
    def test_extract_lowercase_match(self):
        self.assertEqual(
            extract_match_cypher("match (n:Person) return n"),
            "match (n:Person)",
        )

    def test_extract_optional_match_first(self):
        self.assertEqual(
            extract_match_cypher("OPTIONAL MATCH (n:Person) RETURN n"),
            "OPTIONAL MATCH (n:Person)",
        )

    def test_clause_split_ignores_keywords_inside_strings(self):
        query = """
        MATCH (n:Document)
        WHERE n.text CONTAINS "WHERE and RETURN are literal text"
        RETURN n
        """

        self.assertIn(
            'WHERE n.text CONTAINS "WHERE and RETURN are literal text"',
            extract_match_cypher(query),
        )

    def test_union_all_split(self):
        query = """
        MATCH (a:Person) RETURN a
        UNION ALL
        MATCH (b:Company) RETURN b
        """

        parts = split_by_union(query)

        self.assertEqual(len(parts), 2)
        self.assertTrue(parts[0].lstrip().upper().startswith("MATCH"))
        self.assertTrue(parts[1].lstrip().upper().startswith("MATCH"))

    def test_union_inside_string_is_not_split(self):
        query = 'MATCH (n:Document) WHERE n.text = "UNION ALL" RETURN n'

        self.assertEqual(split_by_union(query), [query])

    def test_union_inside_top_level_call_block_is_not_split_as_top_level_union(self):
        query = """
        CALL {
          MATCH (n:Company)-[:operatesIn]->(m0:Industry {name: "publishing"})
          RETURN n, m0 AS m
          UNION
          MATCH (n:Company)-[:hasCEO]->(m1:Person {name: "Nancy McKinstry"})
          RETURN n, m1 AS m
        }
        WITH DISTINCT n
        RETURN count(n)
        """

        self.assertEqual(split_by_union(query), [query.strip()])

    def test_get_ps_cypher_collects_node_ids_and_filters_nulls(self):
        query = """
        MATCH (p:Player)-[:PLAYS_FOR]->(t:Team)
        WHERE t.name = "Chicago Bulls"
        RETURN p.name
        """

        ps_query = get_ps_cypher(query, return_var="node_id1", node_element_id_only=True)

        self.assertIn("id(p)", ps_query)
        self.assertIn("id(t)", ps_query)
        self.assertIn("WHERE node_id IS NOT NULL", ps_query)
        self.assertIn("RETURN node_id AS node_id1", ps_query)

    def test_anonymous_labeled_node_gets_temp_variable(self):
        ps_query = get_ps_cypher(
            'MATCH (:Team {name: "Chicago Bulls"}) RETURN count(*)',
            return_var="node_id1",
            node_element_id_only=True,
        )

        self.assertIn("id(ntmp", ps_query)

    def test_anonymous_unlabeled_node_gets_temp_variable(self):
        ps_query = get_ps_cypher(
            "MATCH () RETURN count(*)",
            return_var="node_id1",
            node_element_id_only=True,
        )

        self.assertIn("id(ntmp", ps_query)

    def test_anonymous_property_node_gets_temp_variable(self):
        ps_query = get_ps_cypher(
            'MATCH ({name: "Alice"}) RETURN count(*)',
            return_var="node_id1",
            node_element_id_only=True,
        )

        self.assertIn("id(ntmp", ps_query)

    def test_top_level_call_union_builds_provenance_from_inner_branches(self):
        ps_query = get_ps_cypher(
            """
            CALL {
              MATCH (n:Company)-[r0:operatesIn]->(m0:Industry {name: "publishing"})
              RETURN n, m0 AS m
              UNION
              MATCH (n:Company)-[r1:hasCEO]->(m1:Person {name: "Nancy McKinstry"})
              RETURN n, m1 AS m
            }
            WITH DISTINCT n
            RETURN count(n)
            """,
            return_var="node_id1",
            node_element_id_only=True,
        )

        self.assertNotIn("CALL {", ps_query)
        self.assertIn("id(n)", ps_query)
        self.assertIn("id(m0)", ps_query)
        self.assertIn("id(m1)", ps_query)
        self.assertEqual(ps_query.count("RETURN node_id AS node_id1"), 2)
        self.assertIn(" UNION ", ps_query)

    def test_unsupported_query_build_fails_closed(self):
        result = build_ps_cypher("RETURN 1", return_var="node_id1", node_element_id_only=True)

        self.assertIsNone(result.query)
        self.assertIn("Unsupported query shape", result.error)


class ProvenanceMetricBehaviorTests(unittest.TestCase):
    def test_identical_invalid_queries_do_not_shortcut_to_one(self):
        runner = FakeQueryRunner(error=RuntimeError("syntax error"))

        result = provenance_subgraph_jaccard_similarity_result(
            pred_cypher="MATCH (n RETURN n",
            target_cypher="MATCH (n RETURN n",
            query_runner=runner,
        )

        self.assertEqual(result.score, 0.0)
        self.assertEqual(len(runner.calls), 1)
        self.assertIn("syntax error", result.target_error)

    def test_empty_empty_provenance_scores_one_after_successful_execution(self):
        runner = FakeQueryRunner(rows_by_alias={"node_id1": [], "node_id2": []})

        result = provenance_subgraph_jaccard_similarity_result(
            pred_cypher="MATCH (n:Missing) RETURN count(n)",
            target_cypher="MATCH (n:Missing) RETURN count(n)",
            query_runner=runner,
        )

        self.assertEqual(result.score, 1.0)
        self.assertEqual(result.union_node_count, 0)

    def test_none_node_ids_are_ignored(self):
        runner = FakeQueryRunner(
            rows_by_alias={
                "node_id1": [1, None],
                "node_id2": [1, None],
            }
        )

        result = provenance_subgraph_jaccard_similarity_result(
            pred_cypher="OPTIONAL MATCH (n:Person) RETURN n",
            target_cypher="OPTIONAL MATCH (n:Person) RETURN n",
            query_runner=runner,
        )

        self.assertEqual(result.score, 1.0)
        self.assertEqual(result.target_node_count, 1)
        self.assertEqual(result.pred_node_count, 1)

    def test_target_cache_reuses_gold_provenance_between_calls(self):
        runner = FakeQueryRunner(
            rows_by_alias={
                "node_id1": [1, 2],
                "node_id2": [2, 3],
            }
        )
        target_cache = {}
        target_cypher = "MATCH (gold:Person) RETURN gold"

        first = provenance_subgraph_jaccard_similarity_result(
            pred_cypher="MATCH (pred:Company) RETURN pred",
            target_cypher=target_cypher,
            query_runner=runner,
            target_cache=target_cache,
        )
        second = provenance_subgraph_jaccard_similarity_result(
            pred_cypher="MATCH (pred:Team) RETURN pred",
            target_cypher=target_cypher,
            query_runner=runner,
            target_cache=target_cache,
        )

        target_calls = [query for query, _ in runner.calls if "node_id1" in query]
        pred_calls = [query for query, _ in runner.calls if "node_id2" in query]
        self.assertEqual(len(target_calls), 1)
        self.assertEqual(len(pred_calls), 2)
        self.assertEqual(first.score, 1 / 3)
        self.assertEqual(second.score, 1 / 3)
        self.assertEqual(second.target_seconds, 0.0)
        self.assertEqual(len(target_cache), 1)

    def test_target_cache_reuses_gold_provenance_errors(self):
        runner = FakeQueryRunner(error=RuntimeError("transaction timeout"))
        target_cache = {}
        target_cypher = "MATCH (gold:Person) RETURN gold"

        first = provenance_subgraph_jaccard_similarity_result(
            pred_cypher="MATCH (pred:Company) RETURN pred",
            target_cypher=target_cypher,
            query_runner=runner,
            target_cache=target_cache,
        )
        second = provenance_subgraph_jaccard_similarity_result(
            pred_cypher="MATCH (pred:Team) RETURN pred",
            target_cypher=target_cypher,
            query_runner=runner,
            target_cache=target_cache,
        )

        self.assertEqual(len(runner.calls), 1)
        self.assertIn("transaction timeout", first.target_error)
        self.assertIn("transaction timeout", second.target_error)
        self.assertEqual(second.target_seconds, 0.0)


if __name__ == "__main__":
    unittest.main()
