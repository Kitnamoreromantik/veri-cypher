from utils.logger import log_banner, logger
from ..states.state import MyState
from rich import print
from rich.panel import Panel

async def route_query(state: MyState):
    """
    Route back to the Query generator or finish based on feedback from the Query evaluator.
    """
    log_banner("ROUTER", fill='-')
    # logger.info(f"\nQuery status: {state.query_evaluation}")
    if state.query_evaluation == "Accept":
        # print(Panel(
        #     f"Accept", 
        #     title="Router", 
        #     title_align="left", 
        #     expand=False)
        # )
        return "Accept"
    elif state.query_evaluation == "Error or empty":
        # print(Panel(
        #     f"Error or empty", 
        #     title="Router", 
        #     title_align="left", 
        #     expand=False)
        # )
        return "Error or empty result"
    else:
        # print(Panel(
        #     f"Incorrect", 
        #     title="Router", 
        #     title_align="left", 
        #     expand=False)
        # )
        return "Logical flaw or incomplete"
