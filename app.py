import os
import json
from typing import List, Optional
from pydantic import BaseModel, Field
from openai import OpenAI

# Initialize the OpenAI-compatible SDK pointing to your local Ollama server
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"  # Standard placeholder value to satisfy the SDK
)

# --- STEP 1: DEFINE TARGET EXTRACTION SCHEMAS ---

class FinancialMetric(BaseModel):
    metric_name: str = Field(description="The name of the financial line item, e.g., Revenue, Net Income.")
    value: float = Field(description="The numeric value of the metric.")
    currency: str = Field(description="The currency code, e.g., USD, EUR.")
    fiscal_period: str = Field(description="The period, e.g., Q3 2025, FY2025.")

class CompanyEarningsSummary(BaseModel):
    company_name: str = Field(description="The official name of the company.")
    ticker: Optional[str] = Field(None, description="The stock ticker symbol if mentioned.")
    key_metrics: List[FinancialMetric] = Field(description="List of key financial performance metrics found.")

# --- STEP 2: DEFINE THE CORE SYSTEM TOOLS ---

def calculate_profit_margin(revenue: float, net_income: float) -> float:
    """Calculates the net profit margin percentage given revenue and net income."""
    if revenue == 0:
        return 0.0
    margin = (net_income / revenue) * 100
    return round(margin, 2)

# Tool schema mapping for the LLM context wrapper
tools = [
    {
        "type": "function",
        "function": {
            "name": "calculate_profit_margin",
            "description": "Calculate the net profit margin percentage of a company based on its revenue and net income values.",
            "parameters": {
                "type": "object",
                "properties": {
                    "revenue": {
                        "type": "number",
                        "description": "The total revenue of the company."
                    },
                    "net_income": {
                        "type": "number",
                        "description": "The net income / profit of the company."
                    }
                },
                "required": ["revenue", "net_income"],
                "additionalProperties": False
            }
        }
    }
]

# --- STEP 3: EXECUTION LOOP AND TOOL DISPATCH ---

raw_report = """
ACME Corp announced its financial results. The company reported a massive surge in total revenue, 
hitting 450 million USD. Net income for the period came in at 90 million USD.
"""

def run_agentic_loop():
    print("Step 1: Dispatching conversation data and tools to local model...")
    
    messages = [
        {"role": "system", "content": "You are a financial analysis assistant. Use the tools provided to calculate requested metrics."},
        {"role": "user", "content": f"{raw_report} Please extract the core numbers and calculate ACME Corp's profit margin."}
    ]
    
    # First inference call to determine if tool execution is required
    response = client.chat.completions.create(
        model="qwen3:4b",
        messages=messages,
        tools=tools,
        tool_choice="auto"
    )
    
    response_message = response.choices[0].message
    tool_calls = response_message.tool_calls
    
    if tool_calls:
        print("\nStep 2: Local model triggered a Tool Call request!")
        for tool_call in tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)
            
            print(f" -> Execution target detected: {function_name}")
            print(f" -> Arguments extracted by model: {function_args}")
            
            if function_name == "calculate_profit_margin":
                # Execute Python computation script locally
                tool_output = calculate_profit_margin(
                    revenue=function_args.get("revenue"),
                    net_income=function_args.get("net_income")
                )
                print(f" -> Local function runtime result: {tool_output}%")
                
                # Append transaction history log payload
                messages.append(response_message)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": function_name,
                    "content": str(tool_output)
                })
                
                print("\nStep 3: Submitting runtime result history mapping back to model for summary synthesis...")
                final_response = client.chat.completions.create(
                    model="qwen3:4b",
                    messages=messages
                )
                print("\n--- SUMMARY RESPONSE ---")
                print(final_response.choices[0].message.content)
    else:
        print("\nNo functional tool conditions met. Standard fallback message context:")
        print(response_message.content)

if __name__ == "__main__":
    run_agentic_loop()