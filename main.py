import asyncio
from dotenv import load_dotenv
load_dotenv()

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import TextMentionTermination
from autogen_ext.models.anthropic import AnthropicChatCompletionClient

async def main():
    model = AnthropicChatCompletionClient(model="claude-sonnet-4-20250514")

    task = "1から10までの合計を計算するPython関数を作成してください"

    # ========== フェーズ1: 設計 ==========
    print("=" * 50)
    print("フェーズ1: 設計")
    print("=" * 50 + "\n")

    architect = AssistantAgent(
        "architect",
        model_client=model,
        system_message="""あなたはソフトウェアアーキテクトです。
要件を受け取り、簡潔な設計書を作成してください。
- 関数名、引数、戻り値
- 処理の流れ（箇条書き）
- エッジケースの考慮
100字程度で簡潔に。"""
    )

    design_reviewer = AssistantAgent(
        "design_reviewer",
        model_client=model,
        system_message="""あなたは設計レビュアーです。
設計書をレビューし、問題があれば指摘してください。
問題なければ「###設計承認###」と出力。
簡潔に（50字程度）。"""
    )

    design_team = RoundRobinGroupChat(
        [architect, design_reviewer],
        termination_condition=TextMentionTermination("###設計承認###"),
        max_turns=4
    )

    design_result = ""
    async for msg in design_team.run_stream(task=task):
        if hasattr(msg, 'content'):
            print(f"[{msg.source}] {msg.content}\n")
            # architectの出力を設計書として保存
            if msg.source == "architect":
                design_result = msg.content

    # ========== フェーズ2: 実装 ==========
    print("\n" + "=" * 50)
    print("フェーズ2: 実装")
    print("=" * 50 + "\n")

    coder = AssistantAgent(
        "coder",
        model_client=model,
        system_message="""あなたはPythonプログラマーです。
設計に基づいてコードを実装してください。
コードのみ出力（説明不要）。"""
    )

    code_reviewer = AssistantAgent(
        "code_reviewer",
        model_client=model,
        system_message="""あなたはコードレビュアーです。
コードの品質（可読性、効率、バグ）をチェック。
問題があれば指摘、なければ「###コード承認###」と出力。
簡潔に（50字程度）。"""
    )

    code_team = RoundRobinGroupChat(
        [coder, code_reviewer],
        termination_condition=TextMentionTermination("###コード承認###"),
        max_turns=4
    )

    code_result = ""
    async for msg in code_team.run_stream(task=f"以下の設計に基づいて実装:\n{design_result}"):
        if hasattr(msg, 'content'):
            print(f"[{msg.source}] {msg.content}\n")
            if msg.source == "coder":
                code_result = msg.content

    # ========== フェーズ3: テスト ==========
    print("\n" + "=" * 50)
    print("フェーズ3: テスト")
    print("=" * 50 + "\n")

    tester = AssistantAgent(
        "tester",
        model_client=model,
        system_message="""あなたはテスターです。
コードをレビューし、テストケースを考えて机上検証してください。
- 正常系: 期待通り動くか
- 境界値: エッジケース
問題なければ「###テスト合格###」と出力。"""
    )

    test_team = RoundRobinGroupChat(
        [tester],
        termination_condition=TextMentionTermination("###テスト合格###"),
        max_turns=1
    )

    async for msg in test_team.run_stream(task=f"以下のコードをテスト:\n{code_result}"):
        if hasattr(msg, 'content'):
            print(f"[{msg.source}] {msg.content}\n")

    # ========== 完了 ==========
    print("\n" + "=" * 50)
    print("全フェーズ完了!")
    print("=" * 50)

asyncio.run(main())
