import asyncio
from dotenv import load_dotenv
load_dotenv()

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import TextMentionTermination
from autogen_ext.models.anthropic import AnthropicChatCompletionClient

async def main():
    model = AnthropicChatCompletionClient(model="claude-sonnet-4-20250514")
    
    coder = AssistantAgent(
        "coder",
        model_client=model,
        system_message="あなたはPythonコーダーです。コードを書いてください。"
    )
    
    reviewer = AssistantAgent(
        "reviewer", 
        model_client=model,
        system_message="あなたはコードレビュアーです。問題があれば指摘し、問題なければ APPROVE と言ってください。"
    )
    
    reviewer = AssistantAgent(
        "reviewer", 
        model_client=model,
        system_message="""あなたはコードレビュアーです。問題があれば指摘してください。問題が完全に解決され承認する場合のみ「###FINAL_APPROVE###」と出力してください。条件付きの場合は絶対にこのキーワードを使わないでください。"""
)
    termination = TextMentionTermination("###FINAL_APPROVE###")
    
    team = RoundRobinGroupChat(
        [coder, reviewer],
        termination_condition=termination,
        max_turns=6
    )
    
    async for message in team.run_stream(task="FizzBuzzをPythonで作って"):
        if hasattr(message, 'content'):
            print(f"{message.source}: {message.content}\n")

asyncio.run(main())
