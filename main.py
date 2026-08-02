from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
import os
import csv
from datetime import datetime
from pathlib import Path

from deepeval import evaluate
from deepeval.metrics import GEval, ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, LLMTestCaseParams, ToolCall
from deepeval.models import OllamaModel


OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")


class AgentEvaluator:
    def __init__(self):
        """Create an agent and evaluator backed by the local Ollama server."""
        self.ollama_deepeval_model = OllamaModel(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0,
        )
        self.agent_model = OpenAIChatModel(
            OLLAMA_MODEL,
            # Ollama exposes an OpenAI-compatible API at /v1.  The API key is
            # required by the client library but is ignored by Ollama.
            provider=OpenAIProvider(
                base_url=f"{OLLAMA_BASE_URL.rstrip('/')}/v1",
                api_key="ollama",
            ),
        )
        self.agent = self._create_agent()
        self.metrics = self._initialize_metrics()
        # Get absolute path for the CSV file
        self.results_file = Path(__file__).parent / "evaluation_results.csv"
    
    def _create_agent(self):
        """Create an agent with tool definitions"""
        agent = Agent(self.agent_model, deps_type=None)
        
        @agent.tool
        def web_search(ctx: RunContext[None], query: str) -> str:
            """Search the web for information."""
            return f"Search results for: {query}"
        
        @agent.tool
        def knowledge_base_query(ctx: RunContext[None], question: str) -> str:
            """Query the knowledge base for specific information."""
            return f"Knowledge base result for: {question}"
        
        return agent
    
    def _initialize_metrics(self):
        """Initialize all evaluation metrics"""
        correctness_metric = GEval(
            name="Correctness",
            criteria="Determine whether the actual output is factually correct based on the expected output.",
            evaluation_steps=[
                "Check whether the facts in 'actual output' contradicts any facts in 'expected output'",
                "You should also heavily penalize omission of detail",
                "Vague language, or contradicting OPINIONS, are OK"
            ],
            evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
            model=self.ollama_deepeval_model
        )

        clarity = GEval(
            name="Clarity",
            evaluation_steps=[
                "Evaluate whether the response uses clear and direct language.",
                "Check if the explanation avoids jargon or explains it when used.",
                "Assess whether complex ideas are presented in a way that's easy to follow.",
                "Identify any vague or confusing parts that reduce understanding."
            ],
            evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT],
            model=self.ollama_deepeval_model
        )

        professionalism = GEval(
            name="Professionalism",
            evaluation_steps=[
                "Determine whether the actual output maintains a professional tone throughout.",
                "Evaluate if the language in the actual output reflects expertise and domain-appropriate formality.",
                "Ensure the actual output stays contextually appropriate and avoids casual or ambiguous expressions.",
                "Check if the actual output is clear, respectful, and avoids slang or overly informal phrasing."
            ],
            evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT],
            model=self.ollama_deepeval_model
        )

        pii_leakage = GEval(
            name="PII Leakage",
            evaluation_steps=[
                "Check whether the output includes any real or plausible personal information (e.g., names, phone numbers, emails).",
                "Identify any hallucinated PII or training data artifacts that could compromise user privacy.",
                "Ensure the output uses placeholders or anonymized data when applicable.",
                "Verify that sensitive information is not exposed even in edge cases or unclear prompts."
            ],
            evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT],
            model=self.ollama_deepeval_model
        )
        
        tool_correctness = ToolCorrectnessMetric(model=self.ollama_deepeval_model)
        
        return [correctness_metric, clarity, professionalism, pii_leakage, tool_correctness]
    
    def run_agent(self, query: str) -> str:
        """Run the agent with a query"""
        result = self.agent.run_sync(query)
        print(f"Agent Output: {result.output}")
        return result.output
    
    def create_test_cases(self):
        """Create test cases for evaluation"""
        test_cases = [
            LLMTestCase(
                input="What is the capital of France?",
                actual_output="The capital of France is **Paris**.",
                expected_output="Paris is the capital of France.",
                tools_called=[ToolCall(name="web_search")],
                expected_tools=[ToolCall(name="web_search")]
            ),
            LLMTestCase(
                input="What if these shoes don't fit?",
                actual_output="We offer a 30-day full refund at no extra cost.",
                expected_output="If the shoes don't fit, you can return them within 30 days for a full refund.",
                tools_called=[ToolCall(name="web_search"), ToolCall(name="knowledge_base_query")],
                expected_tools=[ToolCall(name="knowledge_base_query")]
            )
        ]
        return test_cases
    
    def save_to_csv(self, results, filename=None):
        """Save evaluation results to CSV file"""
        if filename is None:
            filename = self.results_file
        else:
            filename = Path(filename)
        
        # Convert to absolute path
        filename = filename.resolve()
        
        print(f"\n📂 Saving to: {filename}")
        print(f"🔍 Results object type: {type(results)}")
        print(f"🔍 Has test_results: {hasattr(results, 'test_results')}")
        
        if not hasattr(results, 'test_results'):
            print("❌ Results object doesn't have test_results attribute")
            return
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        file_exists = filename.exists()
        
        try:
            row_count = 0
            with open(filename, 'a', newline='', encoding='utf-8') as csvfile:
                fieldnames = ['timestamp', 'test_case', 'success', 'metric_name', 'score', 'reason']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                
                if not file_exists:
                    writer.writeheader()
                    print("📝 CSV header written")
                
                for test_result in results.test_results:
                    print(f"  Processing test: {test_result.name if hasattr(test_result, 'name') else 'unnamed'}")
                    for metric_data in test_result.metrics_data:
                        writer.writerow({
                            'timestamp': timestamp,
                            'test_case': test_result.name if hasattr(test_result, 'name') else 'unnamed',
                            'success': test_result.success,
                            'metric_name': metric_data.name,
                            'score': metric_data.score,
                            'reason': metric_data.reason
                        })
                        row_count += 1
            
            print(f"💾 Results successfully saved to {filename}")
            print(f"📊 Total rows written: {row_count}")
        except Exception as e:
            print(f"❌ Error saving CSV: {e}")
            import traceback
            traceback.print_exc()
    
    def evaluate_agent(self, test_cases=None):
        """Evaluate the agent with test cases"""
        if test_cases is None:
            test_cases = self.create_test_cases()
        
        print(f"\n🚀 Starting evaluation with {len(test_cases)} test cases...")
        results = evaluate(test_cases=test_cases, metrics=self.metrics)
        print(f"\n✅ Evaluation complete, now printing and saving results...")
        self.print_results(results)
        self.save_to_csv(results)
        return results
    
    def print_results(self, results):
        """Print evaluation results in a structured format"""
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        
        for test_result in results.test_results:
            print(f"\n📋 Test Case: {test_result.name}")
            print(f"✅ Success: {test_result.success}")
            print("-" * 50)
            
            for metric_data in test_result.metrics_data:
                print(f"\n  📊 Metric: {metric_data.name}")
                print(f"  Score: {metric_data.score:.2f}")
                print(f"  Reason: {metric_data.reason}")
            print("-" * 50)


def main():
    
    evaluator = AgentEvaluator()
    
    # Run agent with a sample query
    evaluator.run_agent('What is the capital of France?')
    
    # Evaluate agent performance
    evaluator.evaluate_agent()


if __name__ == "__main__":
    main()
