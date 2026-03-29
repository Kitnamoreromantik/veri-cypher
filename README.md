# VQ-GQS: Verified Query Generation System

VQ-GQS is a multi-agent system for generating, executing, and validating Cypher queries for graph databases using Large Language Models (LLMs). The system employs a LangGraph-based workflow to ensure query accuracy and reliability.

## Features

- **Query Generation**: Uses LLMs to generate Cypher queries from natural language questions
- **Query Execution**: Executes queries against Memgraph database
- **Result Evaluation**: Validates query results using LLM-based judges
- **Validation Module**: Includes entity extraction and checking for query correction
- **Feedback Loop**: Aggregates instructions for iterative query improvement
- **Benchmark Support**: Tested on CypherBench and IFC Sample House datasets

## Architecture

The system consists of several key components:

- **Graph Workflow**: LangGraph-based state machine with nodes for generation, execution, evaluation, and validation
- **LLM Integration**: Supports multiple LLM providers (OpenAI, GigaChat, Qwen, Claude, Gemini, DeepSeek)
- **Validation Subgraph**: Dedicated module for entity extraction and query validation
- **Logging and Tracing**: Comprehensive logging with Rich console output and file traces

## Usage

Run experiments on benchmark datasets:

```bash
python app/run_experiments.py
```

Run single questions:

```bash
python app/main.py
```

## Benchmarks

- **CypherBench**: Collection of graph query benchmarks across various domains
- **IFC Sample House**: Building Information Modeling (BIM) dataset

## Dependencies

- LangGraph
- LangChain
- Memgraph
- Rich (for console output)
- httpx
- tqdm

## Configuration

Configure models and paths in `app/settings.py`. Supports multiple LLM providers and dataset configurations.