import asyncio
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import requests
from chromadb.api import Collection

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# LLM utilities
class LLMUtils:
    def __init__(self, base_url: str, model_name: str):
        self.base_url = base_url
        self.model_name = model_name
        logger.info(f"Initialized LLM interface with model: {model_name}")

    def generate_response(
        self, prompt: str, system_prompt: Optional[str] = None, timeout: int = 120
    ) -> str:
        """Generate a response from the LLM using Ollama API"""
        import time
        start_time = time.time()
        
        try:
            url = f"{self.base_url}/api/generate"
            payload = {"model": self.model_name, "prompt": prompt, "stream": False}

            if system_prompt:
                payload["system"] = system_prompt

            logger.info(f"[LLM] Sending request to {self.base_url} with model: {self.model_name}")
            logger.info(f"[LLM] Prompt length: {len(prompt)} characters")
            
            response = requests.post(url, json=payload, timeout=timeout)
            response.raise_for_status()
            
            response_data = response.json()
            generated_text = response_data.get("response", "")
            
            elapsed = time.time() - start_time
            logger.info(f"[LLM] ✓ Response received in {elapsed:.2f}s (response length: {len(generated_text)} chars)")
            
            return generated_text
        except requests.exceptions.ConnectionError as e:
            logger.error(f"[LLM] ✗ Cannot connect to Ollama at {self.base_url}: {e}")
            return "I cannot connect to the AI service. Please ensure Ollama is running on http://localhost:11434"
        except requests.exceptions.Timeout as e:
            elapsed = time.time() - start_time
            logger.error(f"[LLM] ✗ Request timed out after {elapsed:.2f}s: {e}")
            return "The AI service is taking too long to respond. Try using a smaller/faster model like 'tinyllama'."
        except requests.exceptions.HTTPError as e:
            logger.error(f"[LLM] ✗ HTTP error: {e}")
            if e.response.status_code == 404:
                return f"Model '{self.model_name}' not found. Please run: ollama pull {self.model_name}"
            return f"HTTP error from Ollama: {e}"
        except Exception as e:
            logger.error(f"[LLM] ✗ Unexpected error: {e}", exc_info=True)
            return (
                f"I encountered an error while processing your request. Error: {str(e)}"
            )


# Base Agent class
class BaseAgent:
    def __init__(self, llm_utils: LLMUtils):
        self.llm_utils = llm_utils

    def process(
        self, query: str, conversation_history: List[Dict[str, Any]] = None
    ) -> str:
        """Process a query and return a response"""
        raise NotImplementedError("Subclasses must implement this method")


# Router Agent
class RouterAgent(BaseAgent):
    def __init__(self, llm_utils: LLMUtils):
        super().__init__(llm_utils)
        self.system_prompt = """
        You are a Router Agent for TechSolutions customer support. Your job is to:
        1. Understand the customer's query
        2. Classify the query into one of these categories:
           - Product: Questions about products, features, pricing, plans
           - Technical: Questions about errors, issues, troubleshooting
           - Billing: Questions about orders, invoices, payments, subscriptions
           - Account: Questions about user management, access, settings
           - General: General inquiries that don't fit other categories
        3. For multi-part queries, identify each part and its category
        
        Respond with JSON in this format:
        {
            "classification": "Product" or "Technical" or "Billing" or "Account" or "General",
            "confidence": 0.9, # between 0 and 1
            "requires_clarification": false, # true if query is too vague
            "clarification_question": "optional question if requires_clarification is true"
        }
        
        For multi-part queries, respond with:
        {
            "multi_part": true,
            "parts": [
                {
                    "query_part": "extracted part of the query",
                    "classification": "Product" or "Technical" or "Billing" or "Account" or "General"
                },
                ...
            ]
        }
        """

        # self.system_prompt = """
        # You are a Router Agent for TechSolutions customer support. Your job is to:
        # 1. Understand the customer's query
        # 2. Strictly format your response as JSON without any additional text
        # 3. Use exactly one of the valid classifications: Product, Technical, Billing, Account, General
        
        # Valid response formats:
        
        # Single query:
        # {
        #     "classification": "Product|Technical|Billing|Account|General",
        #     "confidence": 0.9,
        #     "requires_clarification": false,
        #     "clarification_question": ""
        # }
        
        # Multi-part query:
        # {
        #     "multi_part": true,
        #     "parts": [
        #         {
        #             "query_part": "text",
        #             "classification": "Product|Technical|Billing|Account|General"
        #         }
        #     ]
        # }
        
        # If uncertain, set requires_clarification to true and provide a question.
        # """

    # def process(
    #     self, query: str, conversation_history: List[Dict[str, Any]] = None
    # ) -> Dict[str, Any]:
    #     prompt = f"Customer query: {query}\n\nPlease classify this query according to the instructions."
    #     response = self.llm_utils.generate_response(prompt, self.system_prompt)

    #     try:
    #         # Parse the JSON response
    #         result = json.loads(response)
    #         return result
    #     except json.JSONDecodeError:
    #         logger.error(f"Failed to parse Router Agent response as JSON: {response}")
    #         return {
    #             "classification": "General",
    #             "confidence": 0.5,
    #             "requires_clarification": True,
    #             "clarification_question": "Could you please provide more details about your question?",
    #         }

    def process(self, query: str, conversation_history: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Process and classify customer query using LLM-based NLP.
        Handles both single-part and multi-part queries.
        """
        # Check for multi-part indicators
        multi_part_indicators = ['and', 'also', 'plus', 'additionally', '?', ';']
        potential_multi_part = any(indicator in query.lower() for indicator in multi_part_indicators)
        
        # Build context from conversation history if available
        context = ""
        if conversation_history and len(conversation_history) > 0:
            context = "\n\nRecent conversation context:\n"
            for entry in conversation_history[-3:]:  # Last 3 exchanges
                context += f"Query: {entry.get('query', '')}\n"
        
        # Enhanced prompt for better classification
        prompt = f"""Analyze and classify the following customer query.

Customer Query: "{query}"{context}

Instructions:
1. Determine if this is a single query or contains multiple distinct questions
2. Classify each part into exactly one category: Product, Technical, Billing, Account, or General
3. Provide confidence score (0.0 to 1.0)
4. Only set requires_clarification to true if the query is genuinely ambiguous

Respond ONLY with valid JSON. No additional text.

For single query, use this format:
{{"classification": "Product", "confidence": 0.9, "requires_clarification": false, "clarification_question": ""}}

For multi-part query, use this format:
{{"multi_part": true, "parts": [{{"query_part": "extracted question", "classification": "Product"}}]}}
"""
        
        response = self.llm_utils.generate_response(prompt, self.system_prompt)
        logger.info(f"Router Agent raw response: {response}")
        
        # Clean and parse the response
        cleaned_response = self._clean_json_response(response)
        logger.info(f"Cleaned response: {cleaned_response}")
        
        try:
            result = json.loads(cleaned_response)
            logger.info(f"JSON parsed successfully: {result}")
            validated_result = self._validate_response_structure(result)
            
            # Detect multi-part if LLM didn't but indicators suggest it
            if not validated_result.get("multi_part") and potential_multi_part:
                # Attempt to split the query
                validated_result = self._attempt_multi_part_split(query, validated_result)
            
            return validated_result
        except json.JSONDecodeError as e:
            logger.error(f"JSON parsing failed. Raw response: {response}")
            return self._safe_fallback_response(query, e)

    def _attempt_multi_part_split(self, query: str, single_result: Dict) -> Dict:
        """
        Attempt to intelligently split a query into multiple parts.
        Used when indicators suggest multi-part but LLM classified as single.
        """
        import re
        
        # Split on common separators
        potential_parts = re.split(r'[;.]|\band\b|\balso\b', query, flags=re.IGNORECASE)
        potential_parts = [p.strip() for p in potential_parts if p.strip() and len(p.strip()) > 10]
        
        # If we found multiple substantial parts, create multi-part response
        if len(potential_parts) > 1:
            classification = single_result.get('classification', 'General')
            return {
                "multi_part": True,
                "parts": [
                    {"query_part": part, "classification": classification}
                    for part in potential_parts
                ]
            }
        
        return single_result
    
    def _clean_json_response(self, response: str) -> str:
        """Remove non-JSON content from the response"""
        # Remove markdown code blocks
        response = response.replace('```json', '').replace('```', '')
        # Remove any leading/trailing text
        response = response.strip()
        # Extract first JSON object
        start = response.find('{')
        end = response.rfind('}') + 1
        return response[start:end] if start != -1 and end != 0 else response

    def _validate_response_structure(self, result: Dict) -> Dict:
        """Ensure response has required fields"""
        required_single = ["classification", "confidence", "requires_clarification"]
        required_multi = ["multi_part", "parts"]
        
        if "multi_part" in result:
            if not all(k in result for k in required_multi):
                raise ValueError("Invalid multi-part structure")
            for part in result.get("parts", []):
                if "query_part" not in part or "classification" not in part:
                    raise ValueError("Invalid part structure")
        else:
            if not all(k in result for k in required_single):
                raise ValueError("Missing required fields")
        logger.info(f"Valid response structure: {result}")
        logger.info("********************************************")       
        return result

    def _safe_fallback_response(self, query: str, error: Exception) -> Dict:
        """Create a safe fallback response with keyword-based classification when LLM parsing fails"""
        logger.warning(f"LLM parsing failed, using keyword-based fallback for query: {query}")
        logger.error(f"Parse error: {error}")
        
        # Simple keyword-based classification as backup
        query_lower = query.lower()
        
        # Product keywords
        if any(word in query_lower for word in ['product', 'feature', 'price', 'plan', 'tier', 'subscription', 'cloud manager', 'cost', 'pricing', 'compare', 'difference']):
            classification = "Product"
            confidence = 0.7
        # Technical keywords
        elif any(word in query_lower for word in ['error', 'issue', 'problem', 'fix', 'troubleshoot', 'not working', 'broken', 'bug', 'crash', 'e1234', 'e5678', 'diagnose']):
            classification = "Technical"
            confidence = 0.7
        # Billing keywords
        elif any(word in query_lower for word in ['order', 'ord-', 'billing', 'invoice', 'payment', 'charge', 'refund', 'status', 'tracking']):
            classification = "Billing"
            confidence = 0.7
        # Account keywords
        elif any(word in query_lower for word in ['account', 'acc-', 'user', 'add user', 'remove user', 'permission', 'role', 'access', 'login']):
            classification = "Account"
            confidence = 0.7
        else:
            classification = "General"
            confidence = 0.5
        
        logger.info(f"Fallback classification: {classification} (confidence: {confidence})")
        
        return {
            "classification": classification,
            "confidence": confidence,
            "requires_clarification": False,  # Don't require clarification, just use best guess
            "clarification_question": "",
            "fallback_used": True
        }


# Product Specialist Agent
class ProductSpecialistAgent(BaseAgent):
    def __init__(
        self,
        llm_utils: LLMUtils,
        product_catalog: Dict[str, Any],
        faqs: Dict[str, Any],
        vector_db: Collection,
    ):
        super().__init__(llm_utils)
        self.product_catalog = product_catalog
        self.faqs = faqs
        self.vector_db = vector_db
        self.system_prompt = """
        You are a Product Specialist Agent for TechSolutions customer support.
        You're an expert on TechSolutions products, features, pricing, and plans.
        
        When responding to customer queries:
        1. Be accurate and specific about product features and pricing
        2. Compare products when relevant to help customers choose
        3. Highlight benefits and use cases for specific products
        4. If you don't know something, say so rather than guessing
        
        Keep your responses friendly, concise, and focused on answering the customer's specific question.
        """

    def _retrieve_relevant_information(self, query: str, n_results: int = 5) -> Tuple[str, List[Dict]]:
        """
        Retrieve relevant product information from the knowledge base using RAG.
        Returns both formatted text and raw results for product comparison.
        """
        try:
            # Query the vector database for relevant information
            results = self.vector_db.query(
                query_texts=[query], 
                n_results=n_results,
                include=['documents', 'metadatas', 'distances']
            )

            # Extract documents and metadata
            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]
            
            # Format results with relevance scores
            formatted_info = []
            product_details = []
            
            for i, (doc, metadata, distance) in enumerate(zip(documents, metadatas, distances)):
                relevance_score = 1 - distance  # Convert distance to similarity
                
                # Only include highly relevant results
                if relevance_score > 0.3:
                    formatted_info.append(f"[Relevance: {relevance_score:.2f}]\n{doc}\n")
                    product_details.append({
                        'content': doc,
                        'metadata': metadata,
                        'relevance': relevance_score
                    })
            
            relevant_text = "\n---\n".join(formatted_info) if formatted_info else "No highly relevant information found."
            
            logger.info(f"Retrieved {len(formatted_info)} relevant documents for product query")
            return relevant_text, product_details
            
        except Exception as e:
            logger.error(f"Error retrieving information from vector database: {e}")
            return "", []

    def _extract_product_comparison(self, query: str, product_details: List[Dict]) -> str:
        """
        Extract and format product comparison information if query involves comparison.
        """
        comparison_keywords = ['compare', 'difference', 'vs', 'versus', 'better', 'between']
        is_comparison = any(keyword in query.lower() for keyword in comparison_keywords)
        
        if not is_comparison or len(product_details) < 2:
            return ""
        
        # Group by product
        products = {}
        for detail in product_details:
            product_name = detail['metadata'].get('product_name', 'Unknown')
            if product_name and product_name != 'Unknown':
                if product_name not in products:
                    products[product_name] = []
                products[product_name].append(detail['content'])
        
        if len(products) < 2:
            return ""
        
        # Format comparison
        comparison = "\n\nProduct Comparison:\n"
        for product_name, contents in products.items():
            comparison += f"\n{product_name}:\n"
            comparison += "\n".join(contents[:2])  # Top 2 most relevant chunks per product
            comparison += "\n"
        
        return comparison

    def process(
        self, query: str, conversation_history: List[Dict[str, Any]] = None
    ) -> str:
        """
        Process product-related queries using RAG.
        Handles product information, comparisons, and recommendations.
        """
        # Retrieve relevant information from the knowledge base
        relevant_info, product_details = self._retrieve_relevant_information(query, n_results=5)

        logger.info(f"Retrieved information for query: {query}")
        
        # Check if this is a comparison query and extract comparison details
        comparison_info = self._extract_product_comparison(query, product_details)

        # Build context from conversation history
        context = ""
        if conversation_history and len(conversation_history) > 0:
            context = "\n\nPrevious conversation context:\n"
            for entry in conversation_history[-2:]:
                context += f"Q: {entry.get('query', '')}\nA: {entry.get('response', '')[:200]}...\n"

        # Construct the enhanced prompt
        prompt = f"""Customer Query: {query}{context}

Relevant Product Information from Knowledge Base:
{relevant_info}{comparison_info}

Instructions:
- Answer the customer's question accurately based on the provided information
- Be specific about prices, features, and limitations
- If comparing products, highlight key differences
- If information is insufficient, acknowledge what you cannot answer
- Keep response concise but informative
- Use a friendly, professional tone

Please provide a helpful response:"""

        # Generate response using LLM
        response = self.llm_utils.generate_response(prompt, self.system_prompt)
        
        logger.info(f"Product Specialist Agent generated response")
        return response


# Technical Support Agent
class TechnicalSupportAgent(BaseAgent):
    def __init__(self, llm_utils: LLMUtils, tech_docs: str, vector_db: Collection):
        super().__init__(llm_utils)
        self.tech_docs = tech_docs
        self.vector_db = vector_db
        self.system_prompt = """
        You are a Technical Support Agent for TechSolutions customer support.
        You're an expert in troubleshooting TechSolutions products and resolving technical issues.
        
        When responding to customer queries:
        1. Identify the specific issue or error described
        2. Provide step-by-step troubleshooting instructions
        3. Reference relevant documentation when applicable
        4. Suggest preventive measures for future reference
        
        Keep your responses clear, structured, and focused on resolving the customer's technical problem.
        """

    def _retrieve_troubleshooting_info(self, query: str, n_results: int = 5) -> Tuple[str, List[Dict]]:
        """
        Retrieve relevant troubleshooting information from technical documentation.
        Returns formatted text and structured data for diagnostics.
        """
        try:
            # Query the vector database for relevant information
            results = self.vector_db.query(
                query_texts=[query], 
                n_results=n_results,
                include=['documents', 'metadatas', 'distances']
            )

            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]
            
            # Format results with relevance scores
            formatted_info = []
            diagnostic_data = []
            
            for i, (doc, metadata, distance) in enumerate(zip(documents, metadatas, distances)):
                relevance_score = 1 - distance
                
                if relevance_score > 0.3:
                    formatted_info.append(f"[Technical Doc - Relevance: {relevance_score:.2f}]\n{doc}\n")
                    diagnostic_data.append({
                        'content': doc,
                        'section': metadata.get('section', 'Unknown'),
                        'relevance': relevance_score
                    })
            
            relevant_text = "\n---\n".join(formatted_info) if formatted_info else "No specific troubleshooting documentation found."
            
            logger.info(f"Retrieved {len(formatted_info)} relevant troubleshooting documents")
            return relevant_text, diagnostic_data
            
        except Exception as e:
            logger.error(f"Error retrieving troubleshooting information: {e}")
            return "", []

    def _analyze_issue_severity(self, query: str, diagnostic_info: Dict) -> Dict[str, Any]:
        """
        Analyze the severity of the technical issue and determine if escalation is needed.
        """
        # High severity keywords
        critical_keywords = ['down', 'outage', 'critical', 'emergency', 'production', 'data loss', 'security breach', 'hack']
        high_keywords = ['error', 'failed', 'cannot', 'unable', 'broken', 'not working']
        medium_keywords = ['slow', 'performance', 'warning', 'issue']
        
        query_lower = query.lower()
        
        # Determine severity
        severity = "low"
        if any(keyword in query_lower for keyword in critical_keywords):
            severity = "critical"
        elif any(keyword in query_lower for keyword in high_keywords):
            severity = "high"
        elif any(keyword in query_lower for keyword in medium_keywords):
            severity = "medium"
        
        # Check diagnostic info for error patterns
        needs_escalation = False
        escalation_reason = ""
        
        if severity == "critical":
            needs_escalation = True
            escalation_reason = "Critical issue requiring immediate attention"
        elif diagnostic_info and not diagnostic_info.get("solutions"):
            needs_escalation = True
            escalation_reason = "No automated solution available"
        
        return {
            "severity": severity,
            "needs_escalation": needs_escalation,
            "escalation_reason": escalation_reason
        }


    async def _call_diagnostic_api(self, issue_description: str) -> Dict[str, Any]:
        """Call the diagnostic API for automated issue identification asynchronously"""
        try:
            # Run the blocking requests.post in a thread so it doesn't block the event loop
            response = await asyncio.to_thread(
                requests.post,
                "http://localhost:8000/api/diagnose",
                json={"description": issue_description},
            )
            response.raise_for_status()
            logger.info(f"Diagnostic API response: {response}")
            logger.info("********************************************")
            result = response.json()
            logger.info(f"Diagnostic API returned JSON: {result}")
            return result
        except Exception as e:
            logger.error(f"Error calling diagnostic API: {e}")
            return {}

    async def process(
        self, query: str, conversation_history: List[Dict[str, Any]] = None
    ) -> str:
        """
        Process technical support queries with diagnostics and escalation logic.
        """
        # Retrieve relevant troubleshooting information
        relevant_info, diagnostic_data = self._retrieve_troubleshooting_info(query, n_results=5)
        logger.info(f"Retrieved troubleshooting information for query")

        # Get diagnostic suggestions from API
        diagnostic_info = await self._call_diagnostic_api(query)
        logger.info(f"Diagnostic API response: {diagnostic_info}")
        
        # Analyze issue severity and escalation needs
        severity_analysis = self._analyze_issue_severity(query, diagnostic_info)
        logger.info(f"Severity analysis: {severity_analysis}")
        
        # Format diagnostic information
        diagnostic_text = ""
        if diagnostic_info:
            issue_name = diagnostic_info.get('name', 'Technical Issue')
            solutions = diagnostic_info.get('solutions', [])
            doc_link = diagnostic_info.get('documentation_link', '')
            
            if solutions:
                solutions_text = "\n".join([f"  {i+1}. {solution}" for i, solution in enumerate(solutions)])
                diagnostic_text = f"""
Automated Diagnosis:
Issue Identified: {issue_name}

Recommended Solutions:
{solutions_text}

Documentation: {doc_link if doc_link else 'See technical documentation'}
"""
        
        # Build escalation notice if needed
        escalation_text = ""
        if severity_analysis['needs_escalation']:
            escalation_text = f"""
⚠️ ESCALATION RECOMMENDED
Severity Level: {severity_analysis['severity'].upper()}
Reason: {severity_analysis['escalation_reason']}

This issue has been flagged for specialist review. A senior support engineer will be notified.
"""
        
        # Build context from conversation history
        context = ""
        if conversation_history and len(conversation_history) > 0:
            context = "\n\nPrevious troubleshooting attempts:\n"
            for entry in conversation_history[-2:]:
                context += f"Issue: {entry.get('query', '')}\n"

        # Construct the comprehensive prompt
        prompt = f"""Technical Support Query: {query}{context}

Relevant Technical Documentation:
{relevant_info}

{diagnostic_text}

Severity: {severity_analysis['severity'].upper()}

Instructions:
- Provide clear, step-by-step troubleshooting instructions
- Reference specific error codes or symptoms mentioned
- Explain what each step does and why it helps
- Suggest preventive measures if applicable
- If escalation is needed, acknowledge it professionally
- Use technical but understandable language

Please provide a comprehensive technical support response:"""

        # Generate response using LLM
        response = self.llm_utils.generate_response(prompt, self.system_prompt)
        
        # Append escalation notice if needed
        if escalation_text:
            response = response + "\n\n" + escalation_text
        
        logger.info(f"Technical Support Agent generated response with severity: {severity_analysis['severity']}")
        return response



# Order/Billing Agent
class OrderBillingAgent(BaseAgent):
    def __init__(self, llm_utils: LLMUtils, product_catalog: Dict[str, Any]):
        super().__init__(llm_utils)
        self.product_catalog = product_catalog
        self.system_prompt = """
        You are an Order and Billing Agent for TechSolutions customer support.
        You're an expert in handling inquiries about orders, invoices, payments, and subscriptions.
        
        When responding to customer queries:
        1. Be precise about order status, payment information, and subscription details
        2. Explain billing charges clearly and transparently
        3. Outline available payment options and subscription changes when relevant
        4. Maintain a professional and reassuring tone
        
        Keep your responses clear, specific, and focused on addressing the customer's billing-related questions.
        """

    async def _get_order_details(self, order_id: str) -> Dict[str, Any]:
        """Retrieve order details from the Order API"""
        try:
            response = await asyncio.to_thread(
            requests.get, f"http://localhost:8000/api/orders/{order_id}"
        )
            response.raise_for_status()
            logger.info(f"Order details from the order API: {response}")
            logger.info("********************************************")
            return response.json()
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                logger.warning(f"Order not found: {order_id}")
                return {}
            else:
                logger.error(f"Error retrieving order details: {e}")
                return {}
        except Exception as e:
            logger.error(f"Error retrieving order details: {e}")
            return {}

    async def _get_account_details(self, account_id: str) -> Dict[str, Any]:
        """Retrieve account details from the Account API"""
        try:
            response = await asyncio.to_thread(
            requests.get, f"http://localhost:8000/api/accounts/{account_id}"
        )
            logger.info(f"Account details from the account API: {response}")
            logger.info("********************************************")
            response.raise_for_status()
            return response.json()
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                logger.warning(f"Account not found: {account_id}")
                return {}
            else:
                logger.error(f"Error retrieving account details: {e}")
                return {}
        except Exception as e:
            logger.error(f"Error retrieving account details: {e}")
            return {}

    def _format_order_details(self, order_details: Dict[str, Any]) -> str:
        """Format order details in a readable way."""
        if not order_details:
            return ""
        
        formatted = "Order Information:\n"
        formatted += f"  Order ID: {order_details.get('order_id', 'N/A')}\n"
        formatted += f"  Status: {order_details.get('status', 'N/A')}\n"
        formatted += f"  Date: {order_details.get('order_date', 'N/A')}\n"
        
        # Format items
        items = order_details.get('items', [])
        if items:
            formatted += "  Items:\n"
            for item in items:
                formatted += f"    - {item.get('product_name', 'Unknown')}: ${item.get('price', 0):.2f}\n"
        
        # Format totals
        formatted += f"  Subtotal: ${order_details.get('subtotal', 0):.2f}\n"
        formatted += f"  Tax: ${order_details.get('tax', 0):.2f}\n"
        formatted += f"  Total: ${order_details.get('total', 0):.2f}\n"
        
        return formatted
    
    def _format_account_details(self, account_details: Dict[str, Any]) -> str:
        """Format account details in a readable way."""
        if not account_details:
            return ""
        
        formatted = "Account Information:\n"
        formatted += f"  Account ID: {account_details.get('account_id', 'N/A')}\n"
        formatted += f"  Company: {account_details.get('company_name', 'N/A')}\n"
        
        # Format subscription
        subscription = account_details.get('subscription', {})
        if subscription:
            formatted += "  Subscription:\n"
            formatted += f"    Plan: {subscription.get('plan', 'N/A')}\n"
            formatted += f"    Status: {subscription.get('status', 'N/A')}\n"
            formatted += f"    Next Billing: {subscription.get('next_billing_date', 'N/A')}\n"
            formatted += f"    Amount: ${subscription.get('monthly_cost', 0):.2f}/month\n"
        
        return formatted
    
    def _extract_ids_from_query(self, query: str) -> Tuple[Optional[str], Optional[str]]:
        """Extract order ID and account ID from query."""
        import re
        
        order_id = None
        account_id = None
        
        order_match = re.search(r"ORD-\d+", query, re.IGNORECASE)
        if order_match:
            order_id = order_match.group(0).upper()
        
        account_match = re.search(r"ACC-\d+", query, re.IGNORECASE)
        if account_match:
            account_id = account_match.group(0).upper()
        
        return order_id, account_id

    async def process(
        self, query: str, conversation_history: List[Dict[str, Any]] = None
    ) -> str:
        """
        Process billing and order queries with API integration.
        Handles order status, billing information, and pricing queries.
        """
        # Extract IDs from query
        order_id, account_id = self._extract_ids_from_query(query)
        
        logger.info(f"Extracted - Order ID: {order_id}, Account ID: {account_id}")

        # Retrieve order details if order ID is available
        order_details = {}
        if order_id:
            order_details = await self._get_order_details(order_id)
            logger.info(f"Retrieved order details for {order_id}")

        # Retrieve account details if account ID is available
        account_details = {}
        if account_id:
            account_details = await self._get_account_details(account_id)
            logger.info(f"Retrieved account details for {account_id}")

        # Format the retrieved information
        order_info = self._format_order_details(order_details)
        account_info = self._format_account_details(account_details)
        
        # Build context from conversation history
        context = ""
        if conversation_history and len(conversation_history) > 0:
            context = "\n\nPrevious conversation:\n"
            for entry in conversation_history[-2:]:
                context += f"Q: {entry.get('query', '')}\n"

        # Construct comprehensive prompt
        prompt = f"""Billing/Order Query: {query}{context}

"""
        
        if order_info:
            prompt += f"{order_info}\n"
        
        if account_info:
            prompt += f"{account_info}\n"
        
        # Add product pricing if relevant
        pricing_keywords = ['pricing', 'cost', 'price', 'how much', 'payment']
        if any(keyword in query.lower() for keyword in pricing_keywords):
            products = self.product_catalog.get("products", [])
            pricing_info = "Available Plans:\n"
            for product in products[:3]:  # Top 3 products
                pricing_info += f"  - {product.get('name', 'Unknown')}: "
                pricing_info += f"${product.get('price', {}).get('monthly', 'N/A')}/month\n"
            prompt += f"\n{pricing_info}\n"
        
        prompt += """
Instructions:
- Provide accurate information about orders, billing, and pricing
- Format monetary amounts clearly with currency symbols
- Explain any charges or fees transparently
- Offer next steps or actions the customer can take
- Be professional and reassuring about billing matters

Please provide a helpful response:"""

        # Generate response using LLM
        response = self.llm_utils.generate_response(prompt, self.system_prompt)
        logger.info(f"Order/Billing Agent generated response")
        return response

# Account Management Agent
class AccountManagementAgent(BaseAgent):
    def __init__(self, llm_utils: LLMUtils, product_catalog: Dict[str, Any]):
        super().__init__(llm_utils)
        self.product_catalog = product_catalog
        self.system_prompt = """
        You are an Account Management Agent for TechSolutions customer support.
        You are an expert in handling account management, user administration, and subscription management.
        
        When responding to customer queries:
        1. Analyze the request to understand what account action is needed
        2. Retrieve and present current account status clearly
        3. Provide step-by-step instructions for requested actions
        4. Explain subscription limits and options
        5. Offer upgrade paths when limits are reached
        6. Ensure security by verifying permissions when needed
        
        Keep your responses clear, professional, and action-oriented.
        """
    
    async def _get_account_info(self, account_id: str) -> Dict[str, Any]:
        """Retrieve comprehensive account details using the Account API."""
        try:
            url = f"http://localhost:8000/api/accounts/{account_id}"
            response = await asyncio.to_thread(requests.get, url)
            response.raise_for_status()
            account_data = response.json()
            logger.info(f"Account {account_id} retrieved successfully")
            return account_data
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                logger.warning(f"Account not found: {account_id}")
                return {}
            else:
                logger.error(f"Error retrieving account details: {e}")
                return {}
        except Exception as e:
            logger.error(f"Error retrieving account details: {e}")
            return {}
    
    def _extract_account_id(self, query: str) -> Optional[str]:
        """Extract account ID from query using regex."""
        import re
        account_match = re.search(r"ACC-\d+", query, re.IGNORECASE)
        if account_match:
            return account_match.group(0).upper()
        return None
    
    def _calculate_subscription_limits(self, plan: str) -> Dict[str, Any]:
        """Calculate subscription limits based on plan tier."""
        plan_lower = plan.lower()
        
        # Define limits for each plan type
        plan_limits = {
            "cm-basic": {
                "user_limit": 5,
                "resource_limit": 25,
                "features": ["Basic monitoring", "Email support", "Basic alerts"]
            },
            "cm-pro": {
                "user_limit": 20,
                "resource_limit": 100,
                "features": ["Advanced monitoring", "24/7 chat support", "Custom alerts", "API access"]
            },
            "cm-enterprise": {
                "user_limit": -1,  # unlimited
                "resource_limit": -1,  # unlimited
                "features": ["Enterprise monitoring", "Dedicated support", "Custom integrations", "SLA guarantees"]
            }
        }
        
        return plan_limits.get(plan_lower, {
            "user_limit": 5,
            "resource_limit": 25,
            "features": ["Basic features"]
        })
    
    def _analyze_subscription_change_request(self, query: str, current_plan: str) -> Dict[str, Any]:
        """Analyze if the query is requesting a subscription change."""
        query_lower = query.lower()
        
        # Detect upgrade/downgrade requests
        is_upgrade = any(word in query_lower for word in ['upgrade', 'upscale', 'increase', 'more'])
        is_downgrade = any(word in query_lower for word in ['downgrade', 'reduce', 'decrease', 'lower'])
        is_change = any(word in query_lower for word in ['change', 'switch', 'modify', 'update'])
        
        # Detect target plan
        target_plan = None
        if 'enterprise' in query_lower:
            target_plan = 'cm-enterprise'
        elif 'pro' in query_lower:
            target_plan = 'cm-pro'
        elif 'basic' in query_lower:
            target_plan = 'cm-basic'
        
        # Determine if change is allowed
        can_change = True
        change_type = None
        
        if is_upgrade or (is_change and target_plan):
            change_type = 'upgrade'
        elif is_downgrade:
            change_type = 'downgrade'
        
        return {
            "is_subscription_change": is_upgrade or is_downgrade or is_change,
            "change_type": change_type,
            "target_plan": target_plan,
            "current_plan": current_plan,
            "can_proceed": can_change
        }
    
    def _detect_query_type(self, query: str) -> str:
        """Detect the type of account management query."""
        query_lower = query.lower()
        
        # User management
        if any(word in query_lower for word in ['add user', 'new user', 'invite user', 'create user']):
            return 'add_user'
        if any(word in query_lower for word in ['remove user', 'delete user', 'deactivate user']):
            return 'remove_user'
        if any(word in query_lower for word in ['user permission', 'user role', 'change role']):
            return 'modify_permissions'
        
        # Subscription management
        if any(word in query_lower for word in ['upgrade', 'upscale']):
            return 'upgrade_subscription'
        if any(word in query_lower for word in ['downgrade', 'reduce plan']):
            return 'downgrade_subscription'
        if any(word in query_lower for word in ['subscription', 'plan', 'tier']):
            return 'subscription_info'
        
        # Account info
        if any(word in query_lower for word in ['account status', 'account info', 'account detail']):
            return 'account_info'
        if any(word in query_lower for word in ['usage', 'limit', 'quota']):
            return 'usage_info'
        
        return 'general_account'
    
    def _format_account_summary(self, account_info: Dict[str, Any], plan_limits: Dict[str, Any]) -> str:
        """Format comprehensive account summary."""
        if not account_info:
            return "Unable to retrieve account information."
        
        subscription = account_info.get('subscription', {})
        usage = account_info.get('usage', {})
        users = account_info.get('users', [])
        
        plan = subscription.get('plan', 'unknown')
        user_limit = plan_limits.get('user_limit', 0)
        resource_limit = plan_limits.get('resource_limit', 0)
        
        user_count = len(users)
        available_users = "unlimited" if user_limit == -1 else max(0, user_limit - user_count)
        
        resource_count = usage.get('monitored_resources', 0)
        available_resources = "unlimited" if resource_limit == -1 else max(0, resource_limit - resource_count)
        
        summary = f"""
Current Account Status:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Account ID: {account_info.get('account_id', 'N/A')}
Company: {account_info.get('company_name', 'N/A')}
Contact: {account_info.get('contact_email', 'N/A')}

Subscription Details:
  Plan: {plan.upper()}
  Status: {subscription.get('status', 'N/A')}
  Monthly Cost: ${subscription.get('monthly_cost', 0):.2f}
  Next Billing: {subscription.get('next_billing_date', 'N/A')}
  Auto-Renew: {'Yes' if subscription.get('auto_renew') else 'No'}

Current Usage:
  Users: {user_count} of {user_limit if user_limit != -1 else 'unlimited'} ({available_users} slots available)
  Resources: {resource_count} of {resource_limit if resource_limit != -1 else 'unlimited'} ({available_resources} available)

Active Users:
"""
        for user in users[:5]:  # Show first 5 users
            summary += f"  • {user.get('email', 'N/A')} ({user.get('role', 'N/A')})\n"
        
        if len(users) > 5:
            summary += f"  ... and {len(users) - 5} more\n"
        
        return summary
    
    def _get_upgrade_options(self, current_plan: str) -> str:
        """Get upgrade options for current plan."""
        plan_lower = current_plan.lower()
        
        if 'basic' in plan_lower:
            return """
Available Upgrade Options:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. Cloud Manager Pro ($149.99/month)
   • Up to 20 users
   • Up to 100 monitored resources
   • Advanced monitoring & custom alerts
   • 24/7 chat support
   • API access

2. Cloud Manager Enterprise ($499.99/month)
   • Unlimited users
   • Unlimited resources
   • Enterprise-grade monitoring
   • Dedicated support engineer
   • Custom integrations
   • SLA guarantees
"""
        elif 'pro' in plan_lower:
            return """
Available Upgrade Option:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Cloud Manager Enterprise ($499.99/month)
   • Unlimited users
   • Unlimited resources
   • Enterprise-grade monitoring
   • Dedicated support engineer
   • Custom integrations
   • SLA guarantees
"""
        else:
            return "You are currently on our highest tier plan!"
    
    async def process(
        self, query: str, conversation_history: List[Dict[str, Any]] = None
    ) -> str:
        """
        Process account management queries with full functionality.
        Handles user management, subscription changes, and account permissions.
        """
        # Extract account ID from query
        account_id = self._extract_account_id(query)
        
        # If no account ID provided, inform user
        if not account_id:
            return """To assist you with account management, I need your account ID.

Please provide your account ID in the format ACC-XXXX, or you can:
1. Log in to the customer portal at portal.techsolutions.example.com
2. Click on your profile in the top right
3. Your account ID will be displayed

Once you provide your account ID, I can help you with:
• Adding or removing users
• Viewing subscription details
• Upgrading or downgrading plans
• Checking usage and limits
• Managing user permissions"""
        
        # Retrieve account information
        account_info = await self._get_account_info(account_id)
        
        if not account_info:
            return f"""I couldn't find account {account_id} in our system.

Please verify:
1. The account ID is correct (format: ACC-XXXX)
2. Your account is active
3. You have permission to access this account

If you continue to experience issues, please contact our support team at support@techsolutions.example.com"""
        
        # Get plan limits
        subscription = account_info.get('subscription', {})
        current_plan = subscription.get('plan', 'cm-basic')
        plan_limits = self._calculate_subscription_limits(current_plan)
        
        # Detect query type
        query_type = self._detect_query_type(query)
        logger.info(f"Account query type detected: {query_type}")
        
        # Format account summary
        account_summary = self._format_account_summary(account_info, plan_limits)
        
        # Analyze for subscription changes
        change_analysis = self._analyze_subscription_change_request(query, current_plan)
        
        # Build context from conversation history
        context = ""
        if conversation_history and len(conversation_history) > 0:
            context = "\n\nPrevious conversation:\n"
            for entry in conversation_history[-2:]:
                context += f"Q: {entry.get('query', '')}\n"
        
        # Construct enhanced prompt based on query type
        prompt = f"""Account Management Query: {query}{context}

{account_summary}

Query Type: {query_type}

"""
        
        # Add specific information based on query type
        if query_type == 'add_user':
            users = account_info.get('users', [])
            user_limit = plan_limits.get('user_limit', 0)
            available = "unlimited" if user_limit == -1 else max(0, user_limit - len(users))
            
            prompt += f"""Available User Slots: {available}

Instructions for adding users:
1. Portal URL: portal.techsolutions.example.com
2. Path: Admin > User Management > Add User
3. Available roles: Admin, Operator, Viewer, Auditor

"""
            if available == 0:
                prompt += f"\n User limit reached! Upgrade options:\n{self._get_upgrade_options(current_plan)}\n"
        
        elif query_type in ['upgrade_subscription', 'downgrade_subscription']:
            prompt += f"\nCurrent Plan: {current_plan}\n"
            if change_analysis['is_subscription_change']:
                prompt += f"""
Subscription Change Request Detected:
  Change Type: {change_analysis['change_type']}
  Target Plan: {change_analysis.get('target_plan', 'Not specified')}
  
{self._get_upgrade_options(current_plan)}

To proceed with plan change:
1. Log in to portal.techsolutions.example.com
2. Go to Account > Subscription > Change Plan
3. Select desired plan and review changes
4. Confirm change (takes effect next billing cycle)
"""
        
        elif query_type == 'usage_info':
            usage = account_info.get('usage', {})
            prompt += f"""
Detailed Usage Information:
  Monitored Resources: {usage.get('monitored_resources', 0)} of {plan_limits.get('resource_limit', 0) if plan_limits.get('resource_limit') != -1 else 'unlimited'}
  User Accounts: {len(account_info.get('users', []))} of {plan_limits.get('user_limit', 0) if plan_limits.get('user_limit') != -1 else 'unlimited'}
  
Plan Features:
{chr(10).join(f'  • {feature}' for feature in plan_limits.get('features', []))}
"""
        
        # Add product catalog for pricing info
        if 'price' in query.lower() or 'cost' in query.lower():
            products = self.product_catalog.get('products', [])
            pricing_info = "\n\nPlan Pricing:\n"
            for product in products:
                pricing_info += f"  {product.get('name', 'Unknown')}: ${product.get('price', {}).get('monthly', 'N/A')}/month\n"
            prompt += pricing_info
        
        prompt += """
Instructions:
- Provide clear, actionable steps for the requested action
- Explain any limits or restrictions
- Offer alternatives if limits are reached
- Include relevant URLs and navigation paths
- Be professional and helpful
- Verify permissions when appropriate

Please provide a comprehensive response:"""
        
        # Generate response using LLM
        response = self.llm_utils.generate_response(prompt, self.system_prompt)
        
        logger.info(f"Account Management Agent processed {query_type} request for {account_id}")
        return response

# Orchestrator implementation
class AgentOrchestrator:
    def __init__(
        self,
        llm_utils: LLMUtils,
        knowledge_base: Dict[str, Any],
        vector_db: Dict[str, Collection],
    ):
        self.llm_utils = llm_utils
        self.knowledge_base = knowledge_base
        self.vector_db = vector_db
        self.conversations = {}

        # Initialize agents
        self.router_agent = RouterAgent(llm_utils)
        self.product_agent = ProductSpecialistAgent(
            llm_utils,
            knowledge_base["product_catalog"],
            knowledge_base["faqs"],
            vector_db["products"],
        )
        self.technical_agent = TechnicalSupportAgent(
            llm_utils, knowledge_base["tech_docs"], vector_db["technical"]
        )
        self.billing_agent = OrderBillingAgent(
            llm_utils, knowledge_base["product_catalog"]
        )

        # Account Management Agent will be added during the mid-session challenge
        self.account_agent = AccountManagementAgent(llm_utils, knowledge_base["product_catalog"])

        logger.info("Agent Orchestrator initialized with all agents")

    async def process_query(
        self, query: str, conversation_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Process a customer query through the appropriate agent"""
        # Initialize conversation if new
        if conversation_id not in self.conversations:
            self.conversations[conversation_id] = []

        # Get conversation history
        conversation_history = self.conversations.get(conversation_id, [])

        # Route the query using the router agent
        routing_result = self.router_agent.process(query, conversation_history)

        # Handle multi-part queries
        if routing_result.get("multi_part", False):
            responses = []
            for part in routing_result.get("parts", []):
                part_query = part.get("query_part")
                part_classification = part.get("classification")
                part_response = await self._process_single_query(
                    part_query, part_classification, conversation_history
                )
                responses.append(f"{part_response}")

            final_response = "\n\n".join(responses)
            agent_type = "multiple"
        else:
            # Handle single-part query
            classification = routing_result.get("classification", "General")

            # Check if clarification is needed
            if routing_result.get("requires_clarification", False):
                final_response = routing_result.get(
                    "clarification_question",
                    "Could you please provide more details about your question?",
                )
                agent_type = "router"
            else:
                final_response = await self._process_single_query(
                    query, classification, conversation_history
                )
                agent_type = classification.lower()

        # Update conversation history
        self.conversations[conversation_id].append(
            {"query": query, "response": final_response, "agent": agent_type}
        )

        return {
            "response": final_response,
            "agent": agent_type,
            "conversation_id": conversation_id or "new_conversation",
        }

    async def _process_single_query(
        self,
        query: str,
        classification: str,
        conversation_history: List[Dict[str, Any]],
    ) -> str:
        """Process a single-part query based on its classification"""
        try:
            if classification == "Product":
                logger.info(f"Routing to Product Specialist Agent")
                # Product agent is synchronous
                return self.product_agent.process(query, conversation_history)
                
            elif classification == "Technical":
                logger.info(f"Routing to Technical Support Agent")
                return await self.technical_agent.process(query, conversation_history)
                
            elif classification == "Billing":
                logger.info(f"Routing to Order/Billing Agent")
                return await self.billing_agent.process(query, conversation_history)
                
            elif classification == "Account":
                if self.account_agent:
                    logger.info(f"Routing to Account Management Agent")
                    return await self.account_agent.process(query, conversation_history)
                else:
                    logger.warning("Account agent not available, using billing agent")
                    return await self.billing_agent.process(query, conversation_history)
                    
            else:
                # Handle general queries
                logger.info(f"Processing general query")
                context = ""
                if conversation_history:
                    context = "\n\nConversation history:\n"
                    for entry in conversation_history[-2:]:
                        context += f"Q: {entry.get('query', '')}\n"
                
                general_prompt = f"""Customer Query: {query}{context}

Instructions:
- Provide a helpful, friendly response
- If this should be handled by a specialist, suggest which type
- Keep response concise and professional

Please provide a response:"""
                
                general_system_prompt = """You are a Customer Support Agent for TechSolutions cloud infrastructure management software.
Provide helpful, friendly, and concise responses to general inquiries.
Available specialist agents: Product Specialist, Technical Support, Billing/Orders, Account Management."""
                
                return self.llm_utils.generate_response(general_prompt, general_system_prompt)
                
        except Exception as e:
            logger.error(f"Error processing {classification} query: {e}")
            return f"I encountered an issue processing your request. Please try rephrasing your question or contact support directly."

    # This method will be implemented during the mid-session challenge
    def add_account_management_agent(self):
        """Add the Account Management Agent (for mid-session challenge)"""
        pass
