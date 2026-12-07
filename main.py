import os
from openai import OpenAI
from dotenv import load_dotenv

# 1. 加载环境变量
load_dotenv()
api_key = os.getenv("ZHIPU_API_KEY")

if not api_key:
    print("错误：未在.env文件中找到 ZHIPU_API_KEY")
    exit()

# 2. 初始化客户端（核心：修改 base_url 指向智谱的兼容接口）
client = OpenAI(
    api_key=api_key,
    base_url="https://open.bigmodel.cn/api/paas/v4/" 
)

# 3. 初始化对话历史
messages = [
    {"role": "system", "content": "你是一个乐于助人的AI助手。"}
]

total_tokens = 0

print("=== 多轮对话系统已启动 (输入 'exit' 退出) ===")

# 4. 主循环
while True:
    user_input = input("\n你: ")
    if user_input.lower() == 'exit':
        break

    # 将用户输入追加到历史
    messages.append({"role": "user", "content": user_input})

    print("AI: ", end="", flush=True) # 准备流式打印

    try:
        # 5. 调用 API (开启 stream=True，模型写 glm-4)
        response = client.chat.completions.create(
            model="glm-4", 
            messages=messages,
            stream=True,
            stream_options={"include_usage": True} # 核心：要求最后返回 Token 消耗量
        )

        ai_reply = ""
        for chunk in response:
            # 流式输出（打字机效果）
            if len(chunk.choices) > 0:
                content = chunk.choices[0].delta.content
                if content:
                    print(content, end="", flush=True)
                    ai_reply += content
            
            # 统计 token (在最后一个 chunk 返回 usage)
            if chunk.usage:
                total_tokens += chunk.usage.total_tokens

        print() # 换行

        # 6. 将 AI 回复追加到历史 (做失忆实验时，注释掉这行)
        messages.append({"role": "assistant", "content": ai_reply})

    except Exception as e:
        print(f"\n[报错]: {e}")

print(f"\n=== 会话结束，本次共消耗 Token: {total_tokens} ===")