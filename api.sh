# 1. 设置 API Key（换成你自己的 key）
$env:OPENAI_API_KEY = "sk-umWKr8EpLEMtYJCYLH2xtL8du6dz6sxUYv6HXvGdLdGLYsl8"

# 如果用的是中转站，还需设置 base URL
$env:OPENAI_BASE_URL = "https://api.bltcy.ai/v1"

# 2. 激活虚拟环境（使用项目内置的 venv）
.\DSR\Scripts\Activate.ps1

# 3. 运行 5 个样本，策略为 hard（最严格过滤）
python run_experiment.py --policy hard --n 5 --rounds 3

# 或者对比跑一组无防御基线
python run_experiment.py --policy none --n 5 --rounds 3
