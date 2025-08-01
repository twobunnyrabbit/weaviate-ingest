# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Python-based Weaviate ingestion project configured with Docker Compose for local development. The project is in early stages with a minimal Python structure and Weaviate vector database setup.

## Development Setup

### Running Weaviate Database
```bash
docker-compose up -d
```

This starts:
- Weaviate database on port 8080 (HTTP API) and 50051 (gRPC)
- Text2vec-transformers service for embeddings (sentence-transformers-multi-qa-MiniLM-L6-cos-v1)
- Reranker-transformers service for reranking (cross-encoder-ms-marco-MiniLM-L-6-v2)

### Running the Application
```bash
python main.py
```

### Stopping Services
```bash
docker-compose down
```

## Architecture

### Weaviate Configuration
- **Database**: Weaviate 1.30.0 with anonymous access enabled
- **Vectorizer**: text2vec-transformers (default)
- **Modules**: text2vec-transformers, reranker-transformers
- **Storage**: Persistent data in `weaviate_data` volume
- **Query Defaults**: Limit set to 25 results

### Project Structure
- `main.py`: Entry point (currently minimal)
- `pyproject.toml`: Python project configuration (requires Python >=3.12)
- `docker-compose.yml`: Weaviate stack configuration
- No dependencies currently specified

## Development Notes

The project uses Python 3.12+ and appears to be set up for vector database operations with Weaviate. The Docker setup includes both embedding generation and reranking capabilities for semantic search applications.