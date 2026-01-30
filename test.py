import os
from orchestrator import TextToSQLOrchestrator


def main():
    print("=" * 80)
    print("🤖 TEXT-TO-SQL AGENT DEMONSTRATION")
    print("=" * 80 + "\n")
    
    # Configurations
    DATABASE_URI = os.getenv("DATABASE_URI")
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    MODEL_NAME = os.getenv("MODEL_NAME")
    
    # Initialize the orchestrator
    print("🚀 Initializing Text-to-SQL Orchestrator...")
    orchestrator = TextToSQLOrchestrator(
        database_uri=DATABASE_URI,
        model_api_key=GEMINI_API_KEY,
        model_name=MODEL_NAME
    )

    print("✅ Orchestrator ready!\n")
    
    while True:
        try:
            user_question = input("\n💬 Your question: ").strip()
            
            if user_question.lower() in ['exit', 'quit', 'q']:
                print("\n👋 Thanks for using Text-to-SQL Agent!")
                break
            
            if not user_question:
                print("Please enter a question.")
                continue
            
            result = orchestrator.query(user_question)
            orchestrator.display_result(result)
            
        except KeyboardInterrupt:
            print("\n\n👋 Thanks for using Text-to-SQL Agent!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    main()