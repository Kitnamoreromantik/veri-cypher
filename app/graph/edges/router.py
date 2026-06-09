from ..states.state import MyState
from ..routing import (
    ROUTE_ACCEPT,
    ROUTE_REVISE_QUERY,
    ROUTE_VALIDATE_ENTITIES,
    infer_query_routing_decision,
)
from utils.logger import log_banner


async def route_query(state: MyState):
    """
    Route back to the Query generator or finish based on feedback from the Query evaluator.
    """
    log_banner("ROUTER", fill="-")
    routing_decision = infer_query_routing_decision(
        state.query_evaluation,
        state.query_result,
        state.query_routing_decision,
    )
    if routing_decision == ROUTE_ACCEPT:
        # print(Panel(
        #     f"Accept",
        #     title="Router",
        #     title_align="left",
        #     expand=False)
        # )
        return "Accept"
    elif routing_decision == ROUTE_VALIDATE_ENTITIES:
        # print(Panel(
        #     f"Validate entities",
        #     title="Router",
        #     title_align="left",
        #     expand=False)
        # )
        return "Validate entities"
    else:
        # print(Panel(
        #     f"Revise query",
        #     title="Router",
        #     title_align="left",
        #     expand=False)
        # )
        return ROUTE_REVISE_QUERY
