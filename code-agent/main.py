"""
main.py - 命令行 REPL 入口

负责：
1. 维护跨轮次的对话历史 history
2. 读取用户输入 -> 追加到 history -> 交给 agent_loop() 跑完
3. 打印模型最终的文本回答
"""

try:
    # 引入 readline 让终端 input() 支持方向键移动、历史命令和正常中文退格
    import readline
    readline.parse_and_bind("set bind-tty-special-chars off")
    readline.parse_and_bind("set input-meta on")
    readline.parse_and_bind("set output-meta on")
    readline.parse_and_bind("set convert-meta off")
except ImportError:
    pass

from agent import agent_loop


def print_last_assistant_text(messages: list) -> None:
    """从 messages 最后一条消息中提取并打印文本块。"""
    if not messages:
        return
    last = messages[-1]
    if last.get("role") != "assistant":
        return

    content = last.get("content")
    if isinstance(content, list):
        for block in content:
            # response.content 里的元素是 SDK 对象，用 getattr 兼容读取
            if getattr(block, "type", None) == "text":
                print(block.text)
    elif isinstance(content, str):
        print(content)


def main() -> None:
    print("Mini Agent Run........")
    print("输入任务按回车执行，输入 q 或 exit 退出。\n")

    history = []  # 保存整个会话的多轮历史消息

    while True:
        try:
            # \001 和 \002 告诉 readline：ANSI 颜色码不占屏幕宽度，避免退格错位
            query = input("\001\033[36m\002s01 >> \001\033[0m\002")
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        query = query.strip()
        if not query:
            continue
        if query.lower() in ("q", "exit"):
            break

        # 把用户输入作为 user 消息追加到历史
        history.append({"role": "user", "content": query})

        # 启动核心循环（可能内部会自己跑 1~N 轮工具调用）
        status = agent_loop(history)

        # 打印最终回复或受控退出原因
        if status == "completed":
            print_last_assistant_text(history)
        else:
            print(f"\033[31m[Agent stopped: {status}]\033[0m")
        print()


if __name__ == "__main__":
    main()