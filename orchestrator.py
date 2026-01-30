from typing import Dict, Any, List
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_classic.prompts import PromptTemplate
from langchain_community.utilities import SQLDatabase

from agents import SQLAgent
from prompts import SYSTEM_PROMPT


class TextToSQLOrchestrator:
    """
    Orchestrator that manages the text-to-SQL workflow using LangChain agents.
    
    This class:
    1. Initializes database and LLM connections
    2. Creates a ReAct agent with SQL tools
    3. Processes natural language queries
    4. Returns SQL queries and execution results
    """
    
    def __init__(
        self, 
        database_uri: str, 
        model_api_key: str, 
        model_name: str = ""
    ):
        """
        Initialize the orchestrator.
        
        Args:
            database_uri: Database connection URI (e.g., "sqlite:///mydatabase.db")
            groq_api_key: Groq API key for LLM access
            model_name: Groq model name (default: llama-3.1-8b-instant)
        """
        # Initialize database connection
        self.db = SQLDatabase.from_uri(database_uri)
        
        # Initialize LLM
        # self.llm = ChatGroq(
        #     api_key=groq_api_key,
        #     model_name=model_name,
        #     temperature=0
        # )

        # self.llm = ChatOpenAI(
        #     model=model_name,
        #     temperature=0.7,
        #     api_key=model_api_key
        # )

        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0.7,
            google_api_key=model_api_key
        )
        
        # Initialize SQL Agent with tools
        self.sql_agent = SQLAgent(self.db, self.llm)
        
        # Create the agent executor
        self.agent_executor = self._create_agent()
        
        print(f"✅ Orchestrator initialized with database: {database_uri}")
        print(f"📊 Available tables: {', '.join(self.db.get_usable_table_names())}")

    def _create_agent(self) -> AgentExecutor:
        """Create the ReAct agent with SQL tools."""
        
        tools = self.sql_agent.get_tools()
        
        # Create prompt template with tool information
        prompt = PromptTemplate(
            template=SYSTEM_PROMPT,
            input_variables=["input", "agent_scratchpad"],
            partial_variables={
                "tools": "\n".join([f"{tool.name}: {tool.description}" for tool in tools]),
                "tool_names": ", ".join([tool.name for tool in tools])
            }
        )

        # Create the ReAct agent
        agent = create_react_agent(
            llm=self.llm,
            tools=tools,
            prompt=prompt
        )

        # Create the agent executor with configuration
        agent_executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,
            max_iterations=10,
            handle_parsing_errors=True,
            return_intermediate_steps=True
        )

        return agent_executor

    def query(self, user_question: str) -> Dict[str, Any]:
        """
        Process a natural language question and return SQL query + results.
        
        Args:
            user_question: Natural language question from user
            
        Returns:
            Dictionary containing:
                - success: bool
                - user_question: str
                - sql_query: str (extracted from execution)
                - result: str (final answer)
                - intermediate_steps: list (agent's reasoning steps)
                - error: str (if success is False)
        """
        try:
            # Execute the agent
            result = self.agent_executor.invoke({"input": user_question})
            
            # Extract SQL query from intermediate steps
            sql_query = self._extract_sql_query(result.get('intermediate_steps', []))
            
            return {
                "success": True,
                "user_question": user_question,
                "sql_query": sql_query,
                "result": result['output'],
                "intermediate_steps": result.get('intermediate_steps', [])
            }
        except Exception as e:
            return {
                "success": False,
                "user_question": user_question,
                "sql_query": None,
                "result": None,
                "error": str(e)
            }

    def _extract_sql_query(self, intermediate_steps: List) -> str:
        """
        Extract the SQL query from intermediate steps.
        
        Args:
            intermediate_steps: List of (action, observation) tuples
            
        Returns:
            The SQL query that was executed, or "SQL query not found"
        """
        for step in intermediate_steps:
            if len(step) >= 2:
                action, observation = step
                if hasattr(action, 'tool') and action.tool == 'query_execution':
                    return action.tool_input
        return "SQL query not found"

    def display_result(self, result: Dict[str, Any]) -> None:
        """
        Display the result in a user-friendly format.
        
        Args:
            result: Result dictionary from query() method
        """
        print("\n" + "=" * 80)
        print("TEXT-TO-SQL QUERY RESULT")
        print("=" * 80)
        
        if result['success']:
            print(f"\n📝 Your Question: {result['user_question']}")
            print(f"\n🔍 Generated SQL Query:\n   {result['sql_query']}")
            print(f"\n✅ Result:\n{result['result']}")
        else:
            print(f"\n📝 Your Question: {result['user_question']}")
            print(f"\n❌ Error: {result['error']}")
        
        print("\n" + "=" * 80)
