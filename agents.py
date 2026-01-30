"""
SQL Agent implementation with 4 tools for Text-to-SQL conversion.
"""

from typing import List, Dict, Any
from abc import ABC, abstractmethod
from langchain.tools import tool
from langchain_groq import ChatGroq
from langchain_community.utilities import SQLDatabase
from prompts import QUERY_CHECKER_PROMPT


class Agents(ABC):
    """Abstract base class defining the interface for database agents."""
    
    @abstractmethod
    def query_execution(self, query: str):
        """Execute the query and return the result."""
        pass

    @abstractmethod
    def get_schema(self, table_names: str):
        """Get the schema of the all tables and also the sample rows of those tables."""
        pass

    @abstractmethod
    def get_tables(self):
        """This gives the list of all tables in the database."""
        pass

    @abstractmethod
    def query_checker(self, query: str):
        """This checks the query is correct or not by passing the query and schema to the LLM."""
        pass


class SQLAgent(Agents):
    """
    SQL Agent that provides 4 tools for database interaction:
    - get_tables: List all available tables
    - get_schema: Get schema and sample rows for tables
    - query_checker: Validate SQL queries using LLM
    - query_execution: Execute validated SQL queries
    """
    
    def __init__(self, db: SQLDatabase, llm: ChatGroq):
        """
        Initialize the SQL Agent.
        
        Args:
            db: SQLDatabase instance for database operations
            llm: ChatGroq LLM instance for query validation
        """
        self.db = db
        self.llm = llm
        self.tools = []
        self._setup_tools()

    def _setup_tools(self):
        """Setup tools with proper binding to instance methods using closures."""
        
        # Capture instance reference for use in closures
        db = self.db
        llm = self.llm

        @tool
        def get_tables() -> str:
            """
            Get the list of all tables in the database.
            Use this tool first to understand what tables are available.
            
            Returns:
                A comma-separated list of table names.
            """
            try:
                tables = db.get_usable_table_names()
                return f"Available tables: {', '.join(tables)}"
            except Exception as e:
                return f"Error getting tables: {str(e)}"

        @tool
        def get_schema(table_names: str) -> str:
            """
            Get the schema of specified tables including sample rows.
            
            Args:
                table_names: Comma-separated table names (e.g., "users,orders" or "customers")
            
            Returns:
                Schema information including column names, types, and sample rows.
            """
            try:
                # Parse table names - handle both comma-separated and single table
                tables = [t.strip() for t in table_names.split(',') if t.strip()]
                schema_info = db.get_table_info(tables)
                return schema_info
            except Exception as e:
                return f"Error getting schema: {str(e)}"

        @tool
        def query_checker(query: str) -> str:
            """
            Validate and correct SQL query syntax before execution.
            Use this tool to check your SQL query before running it.
            
            Args:
                query: SQL query to validate
            
            Returns:
                Validated/corrected SQL query or error message.
            """
            try:
                # Get all table schemas for context
                all_tables = db.get_usable_table_names()
                schema = db.get_table_info(all_tables)
                
                # Format the checker prompt
                checker_prompt = QUERY_CHECKER_PROMPT.format(
                    schema=schema,
                    query=query
                )
                
                response = llm.invoke(checker_prompt)
                return response.content
            except Exception as e:
                return f"Error checking query: {str(e)}"

        @tool
        def query_execution(query: str) -> str:
            """
            Execute a validated SQL query against the database.
            IMPORTANT: Only use this after the query has been validated with query_checker.
            
            Args:
                query: SQL SELECT query to execute
            
            Returns:
                Query results as formatted text.
            """
            try:
                # Safety check: only allow SELECT queries
                query_upper = query.strip().upper()
                if not query_upper.startswith('SELECT'):
                    return "ERROR: Only SELECT queries are allowed for safety reasons."
                
                result = db.run(query)
                return f"Query Results:\n{result}"
            except Exception as e:
                return f"Error executing query: {str(e)}"

        # Store tools as instance attributes
        self.tools = [get_tables, get_schema, query_checker, query_execution]

    def get_tools(self) -> List:
        """Return the list of tools for the agent."""
        return self.tools

    # Implement abstract methods for direct usage (not through tools)
    def query_execution(self, query: str) -> str:
        """Execute the query and return the result."""
        return self.db.run(query)

    def get_schema(self, table_names: str) -> str:
        """Get the schema of the all tables and also the sample rows of those tables."""
        tables = [t.strip() for t in table_names.split(',') if t.strip()]
        return self.db.get_table_info(tables)

    def get_tables(self) -> List[str]:
        """This gives the list of all tables in the database."""
        return self.db.get_usable_table_names()

    def query_checker(self, query: str) -> str:
        """This checks the query is correct or not."""
        all_tables = self.db.get_usable_table_names()
        schema = self.db.get_table_info(all_tables)
        
        checker_prompt = QUERY_CHECKER_PROMPT.format(
            schema=schema,
            query=query
        )
        
        response = self.llm.invoke(checker_prompt)
        return response.content
