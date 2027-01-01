"""Tests for Neptune community decoding in GraphMaintenanceOperations.get_communities_by_nodes."""

from datetime import UTC, datetime
from typing import Any

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.neptune.operations.graph_ops import NeptuneGraphMaintenanceOperations
from graphiti_core.driver.operations.graph_ops import GraphMaintenanceOperations
from graphiti_core.nodes import EntityNode
from graphiti_core.search.search_utils import get_communities_by_nodes


class _FakeDriver:
    """Offline fake driver that simulates Neptune's string-stored embeddings."""

    def __init__(self, provider: GraphProvider, graph_ops: GraphMaintenanceOperations):
        self.provider = provider
        self.graph_ops = graph_ops
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def execute_query(self, cypher_query: str, **params: Any):
        self.calls.append((cypher_query, params))
        if self.provider == GraphProvider.NEPTUNE:
            # Neptune stores name_embedding as a comma-joined string unless the
            # Cypher projection decodes it via split/toFloat.
            decoded = (
                'split(n.name_embedding, ",")' in cypher_query
                and 'toFloat(' in cypher_query
                and 'MATCH (n:Community)' in cypher_query
            )
            embedding: Any = [1.0, 0.5] if decoded else '1.0,0.5'
        else:
            embedding = [1.0, 0.5]

        record = {
            'uuid': 'comm-1',
            'name': 'Engineering',
            'group_id': 'group-a',
            'created_at': datetime(2026, 1, 1, tzinfo=UTC),
            'name_embedding': embedding,
            'summary': 'Engineering community',
        }
        return [record], None, None


@pytest.mark.asyncio
async def test_neptune_get_communities_by_nodes_decodes_name_embedding():
    """Neptune get_communities_by_nodes must decode comma-joined name_embedding strings."""
    driver = _FakeDriver(GraphProvider.NEPTUNE, GraphMaintenanceOperations())
    driver.graph_ops = NeptuneGraphMaintenanceOperations(driver)  # type: ignore[arg-type]
    entity = EntityNode(uuid='entity-1', name='Alice', group_id='group-a')

    communities = await get_communities_by_nodes(driver, [entity])  # type: ignore[arg-type]

    assert len(communities) == 1
    assert communities[0].uuid == 'comm-1'
    assert communities[0].name_embedding == [1.0, 0.5]

    cypher, params = driver.calls[0]
    assert 'MATCH (n:Community)-[:HAS_MEMBER]->(m:Entity)' in cypher
    assert '[x IN split(n.name_embedding, ",") | toFloat(x)] AS name_embedding' in cypher
    assert 'c.name_embedding' not in cypher
    assert params['uuids'] == ['entity-1']


@pytest.mark.asyncio
async def test_neo4j_get_communities_by_nodes_keeps_standard_return_projection():
    """Non-Neptune providers continue using the standard COMMUNITY_NODE_RETURN query."""
    driver = _FakeDriver(GraphProvider.NEO4J, GraphMaintenanceOperations())
    entity = EntityNode(uuid='entity-1', name='Alice', group_id='group-a')

    communities = await get_communities_by_nodes(driver, [entity])  # type: ignore[arg-type]

    assert len(communities) == 1
    assert communities[0].name_embedding == [1.0, 0.5]

    cypher, params = driver.calls[0]
    assert 'MATCH (c:Community)-[:HAS_MEMBER]->(m:Entity)' in cypher
    assert 'c.name_embedding AS name_embedding' in cypher
    assert 'split(' not in cypher
    assert params['uuids'] == ['entity-1']
