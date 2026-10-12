import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from app.core.db import get_db_session, UserMemoryModel

load_dotenv()

def extract_and_save_memory(user_id: str, query: str, assistant_reply: str):
    """
    Runs completely in the background.
    Analyzes the user's query and reply to extract permanent facts and saves them to memory.db via SQLAlchemy ORM.
    """
    print(f"[MEMORY PROFILER] Running background extraction for User {user_id}...")
    
    try:
        # Fast, cheap model for extraction
        llm = ChatGroq(
            api_key=os.getenv("GROQ_API_KEY"),
            model="openai/gpt-oss-20b",
            temperature=0.0
        )
        
        prompt = PromptTemplate.from_template("""
        You are an autonomous memory extraction agent.
        Analyze the user's message and the assistant's reply. Extract ONLY permanent, persistent facts about the user.
        Examples of valid facts: "Lives in New Delhi", "Prefers Python programming", "Is building a RAG application", "Focuses on Indian restaurants".
        Examples of INVALID facts: "Asked about row 5", "Wanted to know the correlation", "Said hello".
        
        User Message: {query}
        Assistant Reply: {reply}
        
        Return a bulleted list of 0 to 3 permanent facts. If there are no permanent facts, just return the word "NONE".
        """)
        
        chain = prompt | llm
        result = chain.invoke({"query": query, "reply": assistant_reply}).content.strip()
        
        if result == "NONE" or not result:
            print("[MEMORY PROFILER] No permanent facts detected.")
            return
            
        facts = [f.strip("- *").strip() for f in result.split("\n") if f.strip("- *").strip()]
    
        with get_db_session() as session:
            added_count = 0
            for fact in facts:
                existing = session.query(UserMemoryModel).filter(
                    UserMemoryModel.user_id == user_id,
                    UserMemoryModel.fact == fact
                ).first()
                
                if not existing:
                    session.add(UserMemoryModel(user_id=user_id, category="profile", fact=fact))
                    added_count += 1
                    
            session.commit()
            print(f"[MEMORY PROFILER] [ORM] 💾 Successfully saved {added_count} new facts for User {user_id}.")
            
    except Exception as e:
        print(f"[MEMORY PROFILER] Background memory extraction failed: {e}")

def get_user_memories(user_id: str):
    """Retrieves all active memories for a user via ORM to inject into system prompts."""
    try:
        with get_db_session() as session:
            memories = session.query(UserMemoryModel).filter(
                UserMemoryModel.user_id == user_id
            ).order_by(UserMemoryModel.created_at.desc()).all()
            return [m.fact for m in memories]
    except Exception as e:
        print(f"[MEMORY PROFILER] ⚠️ Could not fetch user memories: {e}")
        return []

