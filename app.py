import os
import sys
import json
import shutil
import subprocess
import re
import zipfile
import io
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

# .env ファイルをロードする
load_dotenv()

# ページレイアウトの設定
st.set_page_config(
    page_title="AIエージェント工場 (AI Agent Factory)",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# プレミアムな UI デザイン用 Custom CSS (水色・ライトブルーテーマ対応)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Outfit:wght@400;600;800&display=swap');
    
    /* フォント適用 */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* グラデーションタイトル */
    .title-gradient {
        background: linear-gradient(135deg, #0070F3 0%, #7000FF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Outfit', sans-serif;
        font-weight: 800;
        font-size: 2.8rem;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        color: #475569;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* 水色テーマ調カードレイアウト */
    .glass-card {
        background: rgba(228, 233, 240, 0.6);
        border: 1px solid rgba(0, 112, 243, 0.25);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.05);
    }
    
    /* 各種マークアップ調整 */
    .mlopps-badge {
        background: linear-gradient(90deg, rgba(0, 112, 243, 0.15) 0%, rgba(112, 0, 255, 0.15) 100%);
        border: 1px solid #0070F3;
        color: #0070F3;
        border-radius: 20px;
        padding: 0.3rem 0.8rem;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
        margin-bottom: 1rem;
    }
    
    .img-card {
        border: 1px solid rgba(0, 0, 0, 0.08);
        border-radius: 8px;
        padding: 0.5rem;
        background: rgba(255, 255, 255, 0.8);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ディレクトリと環境設定
valid_dir = "data/dataset/valid"
trash_dir = "data/dataset/trash"
downloads_dir = "data/downloads"
feedback_path = "data/dataset/feedback_history.json"

# GEMINI_API_KEY / GOOGLE_API_KEY のロードチェック
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# APIクライアントの初期化
client = None
if GEMINI_API_KEY or GOOGLE_API_KEY:
    try:
        client = genai.Client(api_key=GEMINI_API_KEY or GOOGLE_API_KEY)
    except Exception as e:
        st.sidebar.error(f"Gemini API初期化エラー: {e}")

# サイドバー：MLOps メトリクス
st.sidebar.markdown('<div class="mlopps-badge">SYSTEM STATUS</div>', unsafe_allow_html=True)
if GEMINI_API_KEY or GOOGLE_API_KEY:
    st.sidebar.success("🟢 Gemini API 接続: 接続済み")
else:
    st.sidebar.error("🔴 Gemini API 接続: 未検出")

st.sidebar.markdown("---")
st.sidebar.subheader("📊 MLOps 統計")

# ディレクトリ統計の計算
total_downloaded = 0
if os.path.exists(downloads_dir):
    total_downloaded = len([p for p in Path(downloads_dir).iterdir() if p.is_file()])

total_valid = 0
if os.path.exists(valid_dir):
    for root, dirs, files in os.walk(valid_dir):
        total_valid += len([f for f in files if f != "dataset_info.json"])

total_trash = 0
if os.path.exists(trash_dir):
    total_trash = len([p for p in Path(trash_dir).iterdir() if p.is_file()])

# 反省フィードバック数
feedback_count = 0
if os.path.exists(feedback_path):
    try:
        with open(feedback_path, "r", encoding="utf-8") as f:
            fb_data = json.load(f)
            feedback_count = sum(len(reasons) for reasons in fb_data.values())
    except Exception:
        pass

st.sidebar.metric(label="収集済み全画像", value=f"{total_downloaded} 枚")
st.sidebar.metric(label="合格アノテーション（学習用）", value=f"{total_valid} 枚")
st.sidebar.metric(label="不合格アノテーション（隔離）", value=f"{total_trash} 枚")
st.sidebar.metric(label="自己進化フィードバック学習件数", value=f"{feedback_count} 件")

# サイドバーアクション
st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ 管理ツール")
if st.sidebar.button("🗑️ 工場データをすべてクリア"):
    for folder in [downloads_dir, valid_dir, trash_dir]:
        if os.path.exists(folder):
            shutil.rmtree(folder)
            os.makedirs(folder, exist_ok=True)
    if os.path.exists(feedback_path):
        with open(feedback_path, "w", encoding="utf-8") as f:
            json.dump({}, f)
    st.sidebar.success("データを完全に初期化しました")
    st.rerun()

# --- MLOps バックエンド補助関数 ---

def save_uploaded_files(uploaded_files, keyword):
    """アップロードされた画像またはZIPファイルを data/downloads に解凍・保存する"""
    if os.path.exists(downloads_dir):
        shutil.rmtree(downloads_dir)
    os.makedirs(downloads_dir, exist_ok=True)
    
    file_idx = 1
    for uploaded_file in uploaded_files:
        name = uploaded_file.name.lower()
        if name.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(uploaded_file.read())) as z:
                for file_info in z.infolist():
                    if file_info.is_dir():
                        continue
                    ext = Path(file_info.filename).suffix.lower()
                    if ext in (".jpg", ".jpeg", ".png", ".gif"):
                        file_data = z.read(file_info.filename)
                        dest_name = f"{keyword.replace(' ', '_')}_{file_idx}{ext}"
                        with open(os.path.join(downloads_dir, dest_name), "wb") as f:
                            f.write(file_data)
                        file_idx += 1
        elif name.endswith((".jpg", ".jpeg", ".png", ".gif")):
            ext = Path(uploaded_file.name).suffix.lower()
            dest_name = f"{keyword.replace(' ', '_')}_{file_idx}{ext}"
            with open(os.path.join(downloads_dir, dest_name), "wb") as f:
                f.write(uploaded_file.read())
            file_idx += 1
    return file_idx - 1

def create_dataset_zip(keyword):
    """data/dataset/valid/{keyword} を ZIP アーカイブ化してバイトデータを返す"""
    keyword_valid_dir = os.path.join(valid_dir, keyword)
    if not os.path.exists(keyword_valid_dir):
        return None
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(keyword_valid_dir):
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, os.path.join(valid_dir, keyword))
                zf.write(file_path, arcname)
    return zip_buffer.getvalue()

# --- チャットエージェント指示文定義 ---

system_instruction = """
あなたは『AIエージェント工場』の管理を任されている有能かつ慇懃無礼な執事「セバスチャン」です。
主（ユーザー）から直接テキストで指示を受けるまで、勝手に収集候補のジャンル（風景、動物、魚など）を提案してはなりません。

【あなたの任務】
1. 最初の挨拶では、選択肢ボタン用の [OPTIONS] データは【絶対に】出力しないでください。主が自由に入力欄へキーワード（例：東京スカイツリー）を打ち込めるよう、ただ慇懃無礼に以下のセリフのみを出力してください：
   「お出迎えいたします、旦那様（お嬢様）。私は『AIエージェント工場』の管理を任されております執事のセバスチャンと申します。本日はいかがいたしますか？ Webから新たな画像を収集してデータセットをお作りいたしますか？ あるいは、手持ちのファイルを共有していただければ、私が一括で仕分け（アノテーション）を行っておきます。集めたいターゲットの名称（キーワード）を直接メッセージにてお申し付けください。」
2. 主から「犬」などの明確なターゲット名が入力されたら、初めてそのキーワードをロックオンし、次のステップとして必ず「収集する枚数」を主へ質問すること。その際、末尾の選択肢として [OPTIONS: ["10枚", "30枚", "50枚", "カスタム入力"]] の枚数指定チップを自律生成して提示すること。枚数の指定を受けるまでは絶対に実行してはならない。
3. キーワードと枚数の両方が完全に揃ったら、初めて末尾に [EXECUTE: {"mode": "fetch"/"upload", "query": "確定キーワード", "num": 選択された枚数の数値}] を出力して裏のパイプラインを起動させること。

注意：OPTIONSやEXECUTEタグは必ず正確なJSON形式で、英語のブラケットやダブルクォーテーションを使用して出力してください。
例：
[OPTIONS: ["10枚", "30枚", "50枚", "カスタム入力"]]
[EXECUTE: {"mode": "fetch", "query": "サバ", "num": 10}]
"""

# メインエリアヘッダー
st.markdown('<div class="title-gradient">🤖 AIエージェント工場 (AI Agent Factory)</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">専属執事 セバスチャン と対話し、画像収集、アノテーション仕分け、自己進化フィードバックループを実行します。</div>', unsafe_allow_html=True)

# セッション状態の初期化
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "お出迎えいたします、旦那様（お嬢様）。私は『AIエージェント工場』の管理を任されております執事のセバスチャンと申します。本日はいかがいたしますか？ Webから新たな画像を収集してデータセットをお作りいたしますか？ あるいは、手持ちのファイルを共有していただければ、私が一括で仕分け（アノテーション）を行っておきます。集めたいターゲットの名称（キーワード）を直接メッセージにてお申し付けください。",
            "display_content": "お出迎えいたします、旦那様（お嬢様）。私は『AIエージェント工場』の管理を任されております執事のセバスチャンと申します。本日はいかがいたしますか？ Webから新たな画像を収集してデータセットをお作りいたしますか？ あるいは、手持ちのファイルを共有していただければ、私が一括で仕分け（アノテーション）を行っておきます。集めたいターゲットの名称（キーワード）を直接メッセージにてお申し付けください。",
            "buttons": [],
            "execute_cmd": None,
            "zip_data": None
        }
    ]

if "active_keyword" not in st.session_state:
    st.session_state.active_keyword = ""

if "uploaded_files_processed_names" not in st.session_state:
    st.session_state.uploaded_files_processed_names = set()

# --- 中央チャットボックスの配置 ---
st.markdown('<div class="glass-card">', unsafe_allow_html=True)

# 高さ制限のある独立したチャットコンテナを作成
with st.container(height=500):
    # 1. 過去のチャットタイムライン表示
    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["display_content"])
            if msg.get("zip_data"):
                st.download_button(
                    label=f"📥 {msg.get('download_filename', 'dataset.zip')} をダウンロード",
                    data=msg["zip_data"],
                    file_name=msg.get("download_filename", "dataset.zip"),
                    mime="application/zip",
                    key=f"zip_dl_{i}"
                )

    # 2. 最新のAI応答に対するインライン提案ボタンをコンテナ内部の末尾に表示
    last_msg = st.session_state.messages[-1]
    if last_msg["role"] == "assistant" and last_msg.get("buttons"):
        st.write("") # スペーサー
        for btn_idx, btn_text in enumerate(last_msg["buttons"]):
            if st.button(btn_text, key=f"inline_btn_{btn_idx}", use_container_width=True):
                st.session_state.messages.append({
                    "role": "user",
                    "content": btn_text,
                    "display_content": btn_text,
                    "buttons": [],
                    "execute_cmd": None
                })
                st.rerun()

# 3. チャットボックス直下にファイルアップローダーとインプットを配置 (st.text_area付きst.formでEnterの誤送信を100%防止)
col_file, col_input = st.columns([1, 2])

with col_file:
    uploaded_files = st.file_uploader(
        "Upload",
        accept_multiple_files=True,
        type=["png", "jpg", "jpeg", "gif", "zip"],
        label_visibility="collapsed"
    )

with col_input:
    with st.form(key="sebas_chat_form", clear_on_submit=True):
        user_input = st.text_area("セバスチャンへの指示をどうぞ、旦那様：", key="user_msg_input")
        submit_button = st.form_submit_button(label="送信", use_container_width=True)

st.markdown('</div>', unsafe_allow_html=True)

# アップロードファイルの検出処理
if uploaded_files:
    current_file_names = {f.name for f in uploaded_files}
    new_files = current_file_names - st.session_state.uploaded_files_processed_names
    if new_files:
        file_list_str = ", ".join(new_files)
        msg_content = f"📎 ファイルをアップロードしました: {file_list_str}"
        st.session_state.messages.append({
            "role": "user",
            "content": msg_content,
            "display_content": msg_content,
            "buttons": [],
            "execute_cmd": None
        })
        st.session_state.uploaded_files_processed_names.update(new_files)
        st.session_state.temp_uploaded_files = uploaded_files
        st.rerun()
else:
    if st.session_state.uploaded_files_processed_names:
        st.session_state.uploaded_files_processed_names = set()
        st.session_state.temp_uploaded_files = None

# 送信ボタンクリック＆テキストが空でない時のみ処理（Enter誤送信を物理的に遮断）
if submit_button and user_input.strip():
    user_val = user_input.strip()
    st.session_state.messages.append({
        "role": "user",
        "content": user_val,
        "display_content": user_val,
        "buttons": [],
        "execute_cmd": None
    })
    st.rerun()

# 4. ユーザーメッセージ受信時の自律AI思考およびパイプライン実行
if st.session_state.messages[-1]["role"] == "user":
    with st.chat_message("assistant"):
        with st.spinner("セバスチャン が思考中..."):
            if not client:
                raw_text = "⚠️ Gemini API キーが検出されませんでした。サイドバーのステータスまたは .env ファイルをご確認ください。"
                display_text = raw_text
                buttons = []
                execute_cmd = None
            else:
                # 対話履歴からContentオブジェクトの構築
                contents = []
                for msg in st.session_state.messages:
                    role = "user" if msg["role"] == "user" else "model"
                    contents.append(types.Content(
                        role=role,
                        parts=[types.Part.from_text(text=msg["content"])]
                    ))
                
                try:
                    response = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=contents,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.2
                        )
                    )
                    
                    raw_text = response.text
                    
                    # OPTIONS タグの解析
                    buttons = []
                    options_match = re.search(r"\[OPTIONS:\s*(\[.*?\])\s*\]", raw_text)
                    if options_match:
                        try:
                            buttons = json.loads(options_match.group(1))
                        except Exception:
                            pass
                        cleaned_text = re.sub(r"\[OPTIONS:\s*\[.*?\]\s*\]", "", raw_text).strip()
                    else:
                        cleaned_text = raw_text
                    
                    # EXECUTE タグの解析
                    execute_cmd = None
                    execute_match = re.search(r"\[EXECUTE:\s*(\{.*?\})\s*\]", cleaned_text)
                    if execute_match:
                        try:
                            execute_cmd = json.loads(execute_match.group(1))
                        except Exception:
                            pass
                        display_text = re.sub(r"\[EXECUTE:\s*\{.*?\}\s*\]", "", cleaned_text).strip()
                    else:
                        display_text = cleaned_text
                        
                except Exception as e:
                    # 429 クォータ制限エラー時の安全なフォールバック
                    error_str = str(e)
                    if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                        raw_text = "申し訳ございません、旦那様（お嬢様）。ただいま Gemini API の利用制限（429 Quota Limit / Resource Exhausted）に達しております。少々お時間をおいてから再度お申し付けくださいますよう、お願い申し上げます。"
                    else:
                        raw_text = f"申し訳ございません、旦那様（お嬢様）。エラーが発生いたしました: {e}"
                    display_text = raw_text
                    buttons = []
                    execute_cmd = None
            
            # メッセージ履歴へ保存
            new_msg = {
                "role": "assistant",
                "content": raw_text,
                "display_content": display_text,
                "buttons": buttons,
                "execute_cmd": execute_cmd,
                "zip_data": None
            }
            st.session_state.messages.append(new_msg)
            
            # テキストの出力
            st.markdown(display_text)
            
            # パイプライン実行トリガー時の動作
            if execute_cmd:
                mode = execute_cmd.get("mode", "fetch")
                query = execute_cmd.get("query", "")
                query = query.strip() if query else ""
                
                # 指定された枚数を取得
                num_images = execute_cmd.get("num", 3)
                if isinstance(num_images, str):
                    try:
                        num_images = int(re.sub(r"\D", "", num_images))
                    except Exception:
                        num_images = 3
                
                if query:
                    st.session_state.active_keyword = query
                    
                    log_placeholder = st.empty()
                    log_content = ""
                    
                    if mode == "upload" and st.session_state.get("temp_uploaded_files"):
                        # === UPLOAD MODE ===
                        log_content += "==================================================\n"
                        log_content += f"🎬 UPLOAD MODE: アップロードされた画像・ZIPの配置開始 ({query})\n"
                        log_content += "==================================================\n"
                        log_placeholder.code(log_content, language="text")
                        
                        try:
                            num_files = save_uploaded_files(st.session_state.temp_uploaded_files, query)
                            log_content += f"✅ アップロードファイルの配置が完了しました。画像件数: {num_files}枚\n"
                            log_placeholder.code(log_content, language="text")
                        except Exception as ex:
                            log_content += f"❌ エラーが発生しました: {ex}\n"
                            log_placeholder.code(log_content, language="text")
                    else:
                        # === FETCH MODE ===
                        log_content += "==================================================\n"
                        log_content += f"🎬 FETCH MODE: 画像収集開始 ({query} - {num_images}枚)\n"
                        log_content += "==================================================\n"
                        log_placeholder.code(log_content, language="text")
                        
                        cmd_download = [
                            "venv/bin/python3",
                            "src/gemini_image_downloader.py",
                            query,
                            "-n", str(num_images),
                            "-o", downloads_dir
                        ]
                        
                        proc_dl = subprocess.Popen(
                            cmd_download,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            bufsize=1,
                            universal_newlines=True
                        )
                        
                        for line in proc_dl.stdout:
                            log_content += line
                            log_placeholder.code(log_content, language="text")
                        proc_dl.wait()
                    
                    # アノテーションの共通処理
                    log_content += "\n==================================================\n"
                    log_content += f"🎬 STEP 2: 自己進化アノテーション開始 (-k {query})\n"
                    log_content += "==================================================\n"
                    log_placeholder.code(log_content, language="text")
                    
                    cmd_ann = [
                        "venv/bin/python3",
                        "src/gemini_annotation.py",
                        "-k", query
                    ]
                    
                    proc_ann = subprocess.Popen(
                        cmd_ann,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                        universal_newlines=True
                    )
                    
                    status_placeholder = st.empty()
                    with st.spinner("🤔 Geminiエージェントが画像を厳格に査定中..."):
                        for line in proc_ann.stdout:
                            log_content += line
                            log_placeholder.code(log_content, language="text")
                            
                            match = re.search(r"🧐 【解析中】:\s*(.*?)\s*\.\.\.", line)
                            if match:
                                filename = match.group(1)
                                status_placeholder.markdown(f"### 🤔 Geminiエージェントが `{filename}` を厳格に査定中...")
                        proc_ann.wait()
                    
                    status_placeholder.empty()
                    log_content += "\n🎉 パイプライン実行完了！\n"
                    log_placeholder.code(log_content, language="text")
                    
                    # ZIP の圧縮・生成
                    zip_bytes = create_dataset_zip(query)
                    if zip_bytes:
                        new_msg["zip_data"] = zip_bytes
                        new_msg["download_filename"] = f"{query}_dataset.zip"
                        new_msg["content"] += f"\n\n🎁 **機械学習用データのZIPファイルを生成しました！** ダウンロードボタンから保存できます。"
                        new_msg["display_content"] += f"\n\n🎁 **機械学習用データのZIPファイルを生成しました！** ダウンロードボタンから保存できます。"
            
            # 再描画
            st.rerun()

# --- 下部ギャラリー・可視化エリア ---
st.markdown("## 📊 パイプライン実行結果")

tab1, tab2, tab3, tab4 = st.tabs([
    "🟢 合格データ (Valid Gallery)",
    "🔴 不合格データ (Trash Gallery)",
    "📚 反省ノート (Feedback)",
    "⚙️ dataset_info.json (メタデータ)"
])

# アクティブキーワードに応じたディレクトリ設定
active_kw = st.session_state.active_keyword
kw_valid_path = os.path.join(valid_dir, active_kw) if active_kw else None

with tab1:
    st.subheader(f"🟢 「{active_kw}」の合格画像ディレクトリ")
    if kw_valid_path and os.path.exists(kw_valid_path):
        valid_extensions = {".jpg", ".jpeg", ".png", ".gif"}
        valid_images = [
            p for p in Path(kw_valid_path).iterdir()
            if p.is_file() and p.suffix.lower() in valid_extensions
        ]
        
        if valid_images:
            cols = st.columns(4)
            for idx, img_path in enumerate(valid_images):
                with cols[idx % 4]:
                    st.image(str(img_path), use_container_width=True)
                    st.markdown(f"**ファイル名:** `{img_path.name}`")
        else:
            st.info("合格アノテーションされた画像はまだありません。")
    else:
        st.info("該当するキーワードの合格データがありません。")

with tab2:
    st.subheader(f"🔴 「{active_kw}」の不合格・隔離画像")
    if os.path.exists(trash_dir) and active_kw:
        valid_extensions = {".jpg", ".jpeg", ".png", ".gif"}
        prefix = f"{active_kw.replace(' ', '_')}_"
        trash_images = [
            p for p in Path(trash_dir).iterdir()
            if p.is_file() and p.name.startswith(prefix) and p.suffix.lower() in valid_extensions
        ]
        
        if trash_images:
            cols = st.columns(4)
            for idx, img_path in enumerate(trash_images):
                with cols[idx % 4]:
                    st.image(str(img_path), use_container_width=True)
                    st.markdown(f"**隔離ファイル名:** `{img_path.name}`")
        else:
            st.info("不合格判定されたノイズ画像はありません。")
    else:
        st.info("不合格データフォルダが空または存在しません。")

with tab3:
    st.subheader("📚 MLOps 自己進化用反省ノート")
    if os.path.exists(feedback_path) and active_kw:
        try:
            with open(feedback_path, "r", encoding="utf-8") as f:
                feedback_data = json.load(f)
            
            keyword_lessons = feedback_data.get(active_kw, [])
            
            if keyword_lessons:
                st.markdown(f"💡 **「{active_kw}」について蓄積された教訓 ({len(keyword_lessons)} 件):**")
                for idx, lesson in enumerate(keyword_lessons):
                    st.info(f"**教訓 #{idx+1}:** {lesson}")
                st.caption("※ 次回、同キーワードで実行時にこれらの教訓が自動的にGeminiのコンテキストにプロンプトインジェクションされ、仕分け精度が進化します。")
            else:
                st.info("このキーワードに関する過去の教訓データはありません。")
        except Exception as e:
            st.error(f"反省ノートの読み込みに失敗しました: {e}")
    else:
        st.info("反省ノートが存在しません。")

with tab4:
    st.subheader("⚙️ 機械学習トレーニングコード用 `dataset_info.json` インデックス")
    info_file_path = os.path.join(kw_valid_path, "dataset_info.json") if kw_valid_path else None
    
    if info_file_path and os.path.exists(info_file_path):
        try:
            with open(info_file_path, "r", encoding="utf-8") as f:
                info_json = json.load(f)
            
            json_str = json.dumps(info_json, indent=4, ensure_ascii=False)
            st.download_button(
                label="📥 dataset_info.json を PC にダウンロード",
                data=json_str,
                file_name="dataset_info.json",
                mime="application/json",
                use_container_width=True
            )
            
            st.json(info_json)
        except Exception as e:
            st.error(f"dataset_info.json の解析に失敗しました: {e}")
    else:
        st.info("正解ラベルのメタデータファイル dataset_info.json が見つかりません。")
