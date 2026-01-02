import asyncio
import os
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import TextMessage
from autogen_ext.models.anthropic import AnthropicChatCompletionClient

async def main():
    model = AnthropicChatCompletionClient(model="claude-sonnet-4-20250514")

    # 3人のエージェント定義（AutoGenが内部でメモリを保持）
    affirmative = AssistantAgent(
        "affirmative",
        model_client=model,
        system_message="""あなたはディベートの肯定側ディベーターです。
議題に対して賛成の立場から一貫した主張を展開し、勝利を目指します。
具体的なデータや事例を示し、説得力のある主張を心がけてください。
過去の自分の発言を踏まえて、一貫した論理で議論を展開してください。"""
    )

    negative = AssistantAgent(
        "negative",
        model_client=model,
        system_message="""あなたはディベートの否定側ディベーターです。
議題に対して反対の立場から一貫した主張を展開し、勝利を目指します。
具体的なデータや事例を示し、説得力のある主張を心がけてください。
過去の自分の発言を踏まえて、一貫した論理で議論を展開してください。"""
    )

    judge = AssistantAgent(
        "judge",
        model_client=model,
        system_message="""あなたは中立的なディベートジャッジです。
両者の議論を公平に評価し、勝者を決定します。
評価基準: 論理性、証拠の質、反論の効果性"""
    )

    print("=" * 50)
    print("ディベートシステム (AutoGen版)")
    print("=" * 50)
    print("\n【議題設定のコツ】")
    print("・「〜すべきか？」の形式が議論しやすい")
    print("・賛成/反対が分かれるテーマを選ぶ")
    print("・例: 「週休3日制を導入すべきか？」")
    print("・例: 「小学校でプログラミングを必修にすべきか？」")
    topic = input("\n議題を入力してください: ").strip()

    if not topic:
        topic = "学校給食に毎日牛乳を出すべきか？"
        print(f"(デフォルト議題を使用: {topic})")

    print("\n" + "=" * 50)
    print(f"ディベート開始 | 議題: {topic}")
    print("=" * 50)

    # 出力ディレクトリとファイルの設定（プログラム名と同じディレクトリ）
    script_name = os.path.splitext(os.path.basename(__file__))[0]
    output_dir = script_name
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_topic = topic.replace("？", "").replace("?", "").replace(" ", "_")[:20]
    output_file = os.path.join(output_dir, f"debate_{timestamp}_{safe_topic}.md")

    # ファイル出力用の内容を蓄積
    debate_log = []
    debate_log.append(f"# ディベート記録\n")
    debate_log.append(f"**日時**: {datetime.now().strftime('%Y年%m月%d日 %H:%M:%S')}\n")
    debate_log.append(f"**議題**: {topic}\n")
    debate_log.append(f"\n{'='*50}\n")

    # ディベートのフェーズ定義
    debate_phases = [
        ("肯定側", "立論", affirmative, f"【立論】議題「{topic}」に対して、賛成の立場から立論を行ってください。主張と根拠を300字程度で述べてください。"),
        ("否定側", "立論", negative, f"【立論】議題「{topic}」に対して、反対の立場から立論を行ってください。肯定側の立論を踏まえて、主張と根拠を300字程度で述べてください。"),
        ("否定側", "反駁", negative, "【反駁】肯定側の立論に対して反論してください。相手の主張の弱点や矛盾点を指摘し、300字程度で論理的に反駁してください。"),
        ("肯定側", "反駁", affirmative, "【反駁】否定側の立論と反駁に対して反論してください。相手の主張の弱点や矛盾点を指摘し、300字程度で論理的に反駁してください。"),
        ("肯定側", "最終弁論", affirmative, "【最終弁論】これまでの議論を踏まえ、なぜ肯定側が正しいかを総括してください。最も重要なポイントを強調し、250字程度で説得力のある締めくくりをしてください。"),
        ("否定側", "最終弁論", negative, "【最終弁論】これまでの議論を踏まえ、なぜ否定側が正しいかを総括してください。最も重要なポイントを強調し、250字程度で説得力のある締めくくりをしてください。"),
        ("ジャッジ", "判定", judge, """【判定】両者の議論を公平に評価し、以下を行ってください：
1. 両者の主要な論点を整理
2. 各論点での優劣を判定
3. 総合的な勝者を決定（肯定側 or 否定側）
4. 判定理由を説明"""),
    ]

    # 共有される会話履歴（全エージェントに渡す）
    shared_messages = []

    for display_name, phase, agent, instruction in debate_phases:
        print(f"\n【{display_name}】{phase}")
        print("-" * 40)

        # 現在のエージェントに渡すメッセージを構築
        # 共有履歴 + 今回の指示
        messages_for_agent = shared_messages.copy()
        messages_for_agent.append(TextMessage(content=instruction, source="user"))

        # エージェントを実行（on_messagesを使用してメモリを活用）
        response = await agent.on_messages(messages_for_agent, cancellation_token=None)

        # レスポンスからコンテンツを取得
        content = response.chat_message.content

        print(content)
        print()

        # ログに追加
        debate_log.append(f"\n## 【{display_name}】{phase}\n")
        debate_log.append(f"\n{content}\n")

        # 共有履歴に追加（発言者情報付き）
        shared_messages.append(TextMessage(content=instruction, source="user"))
        shared_messages.append(TextMessage(content=f"【{display_name} {phase}】\n{content}", source=agent.name))

    # ファイルに出力
    debate_log.append(f"\n{'='*50}\n")
    debate_log.append(f"\n**ディベート終了**\n")

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(debate_log))

    print("=" * 50)
    print("ディベート終了")
    print("=" * 50)
    print(f"\n📄 議論内容を保存しました: {output_file}")

asyncio.run(main())
