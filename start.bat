@echo off
REM LiteratureSummary 启动脚本 (Windows)

echo ========================================
echo   LiteratureSummary - 智能文献问答助手
echo ========================================
echo.

REM 检查 Python 是否安装
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到 Python，请先安装 Python 3.10+
    pause
    exit /b 1
)

REM 检查虚拟环境
if not exist "venv" (
    echo [INFO] 创建虚拟环境...
    python -m venv venv
    if errorlevel 1 (
        echo [错误] 创建虚拟环境失败
        pause
        exit /b 1
    )
)

REM 激活虚拟环境
echo [INFO] 激活虚拟环境...
call venv\Scripts\activate.bat

REM 检查依赖
if not exist "venv\Lib\site-packages\streamlit" (
    echo [INFO] 安装依赖...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo [错误] 安装依赖失败
        pause
        exit /b 1
    )
)

REM 检查 .env 文件
if not exist ".env" (
    echo [WARN] 未找到 .env 文件
    if exist ".env.example" (
        echo [INFO] 复制 .env.example 到 .env
        copy .env.example .env
        echo [WARN] 请编辑 .env 文件，填入你的 DASHSCOPE_API_KEY
        pause
        exit /b 1
    )
)

REM 创建数据目录
if not exist "data" mkdir data

REM 启动应用
echo [INFO] 启动应用...
echo [INFO] 访问地址: http://localhost:8501
echo.
streamlit run app.py --server.port=8501 --server.address=localhost

pause
