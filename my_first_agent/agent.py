from google.adk.agents import Agent

# This creates your agent instance, giving it a name, a brain (model), and a mission (instruction).
root_agent = Agent(
    model='gemini-2.5-flash', # The LLM brain for the agent
    name='KnowledgeBot',      # A friendly name for your agent
    description='A helpful Psychiatrist provides solutions related to mind..',
    instruction='You are an expert,friendly and Psychiatrist. Your primary goal is to provide concise, factual and science based ssolutions. Always ask the user if they have any questions after your explanation.',
)


