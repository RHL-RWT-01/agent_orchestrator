# AI Customer Support Agent Orchestrator

A sophisticated multi-agent AI system designed for enterprise customer support, capable of intelligently routing and handling diverse customer inquiries through specialized AI agents.

## Overview

This project implements an intelligent customer support orchestration system for TechSolutions, a B2B SaaS company offering cloud infrastructure management software. The system uses multiple specialized AI agents powered by LLMs and RAG (Retrieval-Augmented Generation) to provide accurate, context-aware responses to customer queries.

## Key Features

- **Intelligent Query Routing**: Automatically classifies and routes customer inquiries to appropriate specialized agents
- **Multi-Agent Architecture**: Five specialized agents working in coordination:
  - **Router Agent**: Classifies queries and handles multi-part questions
  - **Product Specialist Agent**: Answers product-related questions using RAG
  - **Technical Support Agent**: Diagnoses issues and provides troubleshooting steps
  - **Order/Billing Agent**: Handles order status and billing inquiries
  - **Account Management Agent**: Manages user accounts and subscriptions
- **RAG Implementation**: Vector database-powered retrieval for accurate information extraction
- **Conversation Context**: Maintains context across multiple conversation turns
- **External API Integration**: Real-time data fetching for orders, accounts, and diagnostics
- **RESTful API**: FastAPI-based server with comprehensive endpoints
- **Real-time Metrics**: System monitoring and performance tracking

## Tech Stack

- **Backend**: Python, FastAPI
- **AI/ML**: Ollama (Gemma2), LangChain, Sentence Transformers
- **Vector Database**: ChromaDB
- **Containerization**: Docker
- **API**: RESTful with CORS support
- **Testing**: Automated test suite with custom scenarios

## Architecture

```
┌─────────────────┐
│   Client/UI     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   FastAPI       │
│   Server        │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Orchestrator   │
└────────┬────────┘
         │
    ┌────┴────┬────────┬──────────┬────────┐
    ▼         ▼        ▼          ▼        ▼
┌────────┐ ┌─────┐ ┌──────┐ ┌────────┐ ┌─────────┐
│Router  │ │Prod │ │Tech  │ │Billing │ │Account  │
│Agent   │ │Agent│ │Agent │ │Agent   │ │Agent    │
└────────┘ └─────┘ └──────┘ └────────┘ └─────────┘
              │        │
              ▼        ▼
         ┌──────────────────┐
         │   ChromaDB       │
         │  Vector Store    │
         └──────────────────┘
```

## Project Structure

```
.
├── agent_implementations.py    # Core agent logic and orchestration
├── main.py                     # FastAPI server with API endpoints
├── data_utils.py              # Data processing and vector DB utilities
├── setup.py                   # Vector store initialization script
├── test_ui.html              # Web-based testing interface
├── requirements.txt          # Python dependencies
├── Dockerfile               # Container configuration
├── data/
│   ├── product_catalog.json        # Product information
│   ├── tech_documentation.md       # Technical documentation
│   ├── faq.json                    # Frequently asked questions
│   └── customer_conversations.jsonl # Sample conversations
├── chroma_db/                # Vector database storage (auto-generated)
└── tests/
    ├── automated_tester.py   # Automated testing suite
    └── test_scenarios.md     # Test case scenarios
```

## Setup Instructions

### Prerequisites

- Python 3.8+
- Ollama (for local LLM inference)
- Docker (optional, for containerized deployment)

### Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/RHL-RWT-01/agent_orchestrator.git
   cd agent_orchestrator
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Install and setup Ollama**

   ```bash
   # Download from https://ollama.com/download
   # Pull the required model
   ollama pull gemma2:2b
   ```

4. **Initialize the vector store**

   ```bash
   python setup.py
   ```

5. **Start the server**
   ```bash
   python main.py
   ```

The server will start at `http://localhost:8000`

## Usage

### Web Interface

Open `test_ui.html` in your browser to access the interactive testing interface.

### API Endpoints

- **POST** `/api/query` - Submit a customer support query

  ```json
  {
    "query": "What are the features of Cloud Manager Pro?",
    "conversation_id": "optional-session-id"
  }
  ```

- **GET** `/health` - System health check
- **GET** `/metrics` - Performance metrics
- **GET** `/agents` - List available agents
- **GET** `/conversations/{id}` - Get conversation history
- **GET** `/api/orders/{order_id}` - Get order details
- **GET** `/api/accounts/{account_id}` - Get account information

### Example Queries

**Product Query:**

```
"What are the features of Cloud Manager Pro?"
```

**Technical Support:**

```
"I'm getting error E1234 when connecting to the API. How do I fix this?"
```

**Billing Query:**

```
"What is the status of order ORD-1001?"
```

**Account Management:**

```
"I need to add users to my account ACC-1111. How many slots are available?"
```

**Multi-part Query:**

```
"What's the difference between Pro and Enterprise plans? Also, check order ORD-1002."
```

## Testing

Run the automated test suite:

```bash
python tests/automated_tester.py --api-url http://localhost:8000 --model gemma2:2b
```

## Docker Deployment

Build and run with Docker:

```bash
docker build -t support-agent-orchestrator .
docker run -p 8000:8000 support-agent-orchestrator
```

## Performance

- **Query Classification**: ~95% accuracy
- **Average Response Time**: 5-8 seconds per query
- **Concurrent Requests**: Supports async processing
- **Vector Search**: Sub-second retrieval with 0.3+ relevance threshold

## Configuration

Environment variables (optional):

```bash
export OLLAMA_BASE_URL="http://localhost:11434"
export MODEL_NAME="gemma2:2b"
export DATA_DIR="data"
export DB_DIR="chroma_db"
```

## Future Enhancements

- [ ] Streaming responses for real-time feedback
- [ ] Multi-language support
- [ ] Advanced analytics dashboard
- [ ] Conversation history persistence
- [ ] Custom model fine-tuning
- [ ] Integration with ticketing systems

## License

MIT License

## Author

Rahul Rawat - [GitHub](https://github.com/RHL-RWT-01)

