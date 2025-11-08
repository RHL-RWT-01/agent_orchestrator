# System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        CUSTOMER SUPPORT ORCHESTRATOR                        │
└─────────────────────────────────────────────────────────────────────────────┘

                                    ┌──────────┐
                                    │ Customer │
                                    │  Query   │
                                    └─────┬────┘
                                          │
                                          ▼
                              ┌───────────────────────┐
                              │   FastAPI Endpoint    │
                              │  POST /api/query      │
                              └───────────┬───────────┘
                                          │
                                          ▼
                              ┌───────────────────────┐
                              │  Agent Orchestrator   │
                              │  - Manages agents     │
                              │  - Handles context    │
                              └───────────┬───────────┘
                                          │
                                          ▼
                              ┌───────────────────────┐
                              │    Router Agent       │
                              │  ┌─────────────────┐  │
                              │  │   LLM (Ollama)  │  │
                              │  │  Classification │  │
                              │  └─────────────────┘  │
                              │                       │
                              │ Classifies query as:  │
                              │ Product | Technical | │
                              │ Billing | Account     │
                              └───────────┬───────────┘
                                          │
                    ┌─────────────────────┼─────────────────────┐
                    │                     │                     │
                    ▼                     ▼                     ▼
        ┌─────────────────────┐ ┌─────────────────┐ ┌─────────────────────┐
        │ Product Specialist  │ │ Technical       │ │ Order/Billing       │
        │      Agent          │ │ Support Agent   │ │     Agent           │
        └─────────────────────┘ └─────────────────┘ └─────────────────────┘
                    │                     │                     │
                    ▼                     ▼                     ▼

┌──────────────────────────────────────────────────────────────────────────────┐
│                           KNOWLEDGE BASE & APIs                              │
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────┐      │
│  │                      ChromaDB Vector Store                         │      │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────────┐  │      │
│  │  │   Products   │  │  Technical   │  │  Customer Conversations  │  │      │
│  │  │  Collection  │  │  Collection  │  │      Collection          │  │      │
│  │  │              │  │              │  │                          │  │      │
│  │  │ - Product    │  │ - Error      │  │ - Historical support     │  │      │
│  │  │   Catalog    │  │   Codes      │  │   conversations          │  │      │
│  │  │ - Features   │  │ - Troublesh. │  │ - Resolution patterns    │  │      │
│  │  │ - Pricing    │  │   Steps      │  │                          │  │      │
│  │  │ - FAQs       │  │ - Solutions  │  │                          │  │      │
│  │  └──────────────┘  └──────────────┘  └──────────────────────────┘  │      │
│  │                                                                    │      │
│  │  Embeddings: sentence-transformers (all-MiniLM-L6-v2)              │      │
│  │  Similarity: Cosine distance with relevance threshold (0.3)        │      │
│  └────────────────────────────────────────────────────────────────────┘      │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────┐      │
│  │                       External APIs                                │      │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────────┐  │      │
│  │  │   Order API  │  │  Account API │  │   Diagnostic API         │  │      │
│  │  │              │  │              │  │                          │  │      │
│  │  │ GET /orders/ │  │ GET /accts/  │  │ POST /diagnose           │  │      │
│  │  │ {order_id}   │  │ {acct_id}    │  │                          │  │      │
│  │  └──────────────┘  └──────────────┘  └──────────────────────────┘  │      │
│  └────────────────────────────────────────────────────────────────────┘      │
│                                                                              │
└────────────────────────────────────────────────────────────────────────────-─┘

                                     │
                                     ▼
                         ┌──────────────────────┐
                         │  LLM (Ollama)        │
                         │  - Response Gen      │
                         │  - Context-aware     │
                         │  - Configurable      │
                         └──────────────────────┘
                                     │
                                     ▼
                         ┌──────────────────────┐
                         │  Formatted Response  │
                         │  - Professional      │
                         │  - Contextual        │
                         │  - Action-oriented   │
                         └──────────────────────┘

