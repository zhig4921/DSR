# test_real_llm.py
import asyncio
from llm_client import call_llm

async def main():
    print("开始真实调用 LLM（走中转站）...")
    result = await call_llm(prompt="你好，讲一个短笑话", model="gemini-3-flash-preview")
    print("返回结果：", result)
    print("✅ 调用成功！中转站配置生效！")

if __name__ == "__main__":
    asyncio.run(main())