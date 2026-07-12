import os
import sys
import json
import shutil
import time
import argparse
import random
import re
from pathlib import Path
from google import genai
from google.genai import types
from dotenv import load_dotenv
from pydantic import BaseModel
from PIL import Image

# 環境変数の読み込み (.envからGEMINI_API_KEYを取得)
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    print("エラー: GEMINI_API_KEY が .env ファイルに見つかりません。")
    exit(1)

# クライアントの初期化 (Google GenAI SDK)
client = genai.Client(api_key=GEMINI_API_KEY)

# 判定結果を受け取るためのJSONスキーマ定義
class ImageValidation(BaseModel):
    is_valid: bool
    reason: str
    confidence_score: float # 0.0 ~ 1.0

def is_valid_image_file(path: str) -> bool:
    """Pillow を使用して画像ファイルが壊れておらず、有効であるか検証する"""
    try:
        if not os.path.exists(path):
            return False
        if os.path.getsize(path) < 1024:  # 1KB未満は無効とする
            return False
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False

def update_dataset_info(directory: str, keyword: str, filename: str, confidence: float):
    """キーワード別ディレクトリ内の dataset_info.json を自動生成・更新する"""
    info_path = os.path.join(directory, "dataset_info.json")
    info_data = {"keyword": keyword, "images": []}
    
    if os.path.exists(info_path):
        try:
            with open(info_path, "r", encoding="utf-8") as f:
                info_data = json.load(f)
        except Exception:
            pass
            
    # 重複して画像情報が追加されないようにチェック
    image_names = [img.get("filename") for img in info_data.get("images", [])]
    if filename not in image_names:
        info_data["images"].append({
            "filename": filename,
            "label": keyword,
            "confidence_score": confidence
        })
        
    try:
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(info_data, f, indent=4, ensure_ascii=False)
    except Exception as e:
        print(f"⚠️ dataset_info.json の書き込みに失敗しました: {e}")

def analyze_image(image_path: str, keyword: str, feedback_history: list = None) -> dict:
    """Gemini APIを使用して、画像がキーワードに適しているか判定する (429エラー時は自動で再試行します)"""
    print(f"🧐 【解析中】: {os.path.basename(image_path)} ...")
    
    max_retries = 3
    base_delay = 20
    
    for attempt in range(max_retries + 1):
        try:
            # 画像ファイルを開く
            with open(image_path, "rb") as f:
                image_bytes = f.read()
                
            # 拡張子から MIME タイプを判定
            suffix = Path(image_path).suffix.lower()
            if suffix == ".png":
                mime_type = "image/png"
            elif suffix == ".gif":
                mime_type = "image/gif"
            elif suffix in (".jpg", ".jpeg"):
                mime_type = "image/jpeg"
            else:
                mime_type = "image/jpeg" # デフォルト値
                
            image_part = types.Part.from_bytes(
                data=image_bytes,
                mime_type=mime_type,
            )
            
            # 的確にゴミを弾くためのプロンプト
            prompt = f"""
            あなたは機械学習のデータセット作成の専門家です。
            提供された画像が、検索キーワード「{keyword}」のトレーニングデータとして適切かどうかを厳格に判定してください。
            
            【判定基準】
            1. キーワードそのもの、あるいはそのキャラクターや生物が明確に写っている場合は true。
            2. ただし、以下の場合は「不適切（false）」と判定してください：
               - キーワードが生物やキャラなのに、「料理（焼き魚など）」の写真である場合
               - 本物ではなく「おもちゃ、モニュメント、模型、彫像（例：猫の石像など）」である場合
               - ドアップすぎて全体像が全くわからない、局所的な部位だけの場合
               - 全く関係のない物体（例：ウルトラマンノアを求めたのに猫が写っているなど）の場合
            """
            
            # 過去の教訓（フィードバック履歴）があれば指示を追加
            if feedback_history:
                lessons = "\n".join([f"- {reason}" for reason in feedback_history])
                prompt += f"""
            
            【過去の教訓】
            以前、以下のようなノイズ画像に騙されそうになりました。今回はこれらを特に厳格にチェックして排除してください：
            {lessons}
                """
            
            # Gemini APIを呼び出し（最新の gemini-2.5-flash を使用）
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[image_part, prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ImageValidation,
                    temperature=0.1 # 判定のブレをなくすため低めに設定
                ),
            )
            
            # JSONとしてパースして辞書で返す
            return json.loads(response.text)
            
        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                if attempt < max_retries:
                    # エラーメッセージから待機秒数を抽出（例: "Please retry in 38.444s"）
                    match = re.search(r"retry in ([\d\.]+)s", error_str)
                    sleep_time = float(match.group(1)) + 2.0 if match else base_delay
                    
                    print(f"⚠️ APIレート制限 (429 RESOURCE_EXHAUSTED) に達しました。{sleep_time:.1f}秒間待機した後に再試行します (試行 {attempt + 1}/{max_retries})...")
                    time.sleep(sleep_time)
                    continue
            
            print(f"❌ APIエラー発生 ({os.path.basename(image_path)}): {e}")
            return {"is_valid": False, "reason": f"APIエラー: {e}", "confidence_score": 0.0}

def main():
    # 引数の解析
    parser = argparse.ArgumentParser(description="Gemini API を使用して画像を自動アノテーションします。")
    parser.add_argument("-k", "--keyword", type=str, default=None, help="特定のキーワードの画像のみを処理します")
    args = parser.parse_args()

    # 設定情報
    download_dir = "data/downloads"
    valid_dir = "data/dataset/valid"
    trash_dir = "data/dataset/trash"
    feedback_path = "data/dataset/feedback_history.json"
    
    # フォルダの自動作成
    os.makedirs(valid_dir, exist_ok=True)
    os.makedirs(trash_dir, exist_ok=True)
    os.makedirs(os.path.dirname(feedback_path), exist_ok=True)
    
    # 過去の反省ログ（フィードバック履歴）の読み込み
    feedback_data = {}
    if os.path.exists(feedback_path):
        try:
            with open(feedback_path, "r", encoding="utf-8") as f:
                feedback_data = json.load(f)
        except Exception:
            pass
            
    # data/downloads 内の画像（jpg, jpeg, png, gif）を全取得
    image_extensions = {".jpg", ".jpeg", ".png", ".gif"}
    image_paths = []
    
    download_path = Path(download_dir)
    if download_path.exists():
        image_paths = [
            str(p) for p in download_path.iterdir()
            if p.is_file() and p.suffix.lower() in image_extensions
        ]
        
    # キーワードが指定された場合、そのキーワードの画像のみをフィルタリング
    if args.keyword:
        target_prefix = f"{args.keyword.replace(' ', '_')}_"
        image_paths = [p for p in image_paths if os.path.basename(p).startswith(target_prefix)]
        print(f"🔍 キーワード「{args.keyword}」に一致する画像のみを処理します。")
    
    if not image_paths:
        print(f"⚠️ 処理対象の画像が見つかりません。")
        return
        
    # 現在のキーワードに対応する過去の教訓を抽出（上限10件）
    keyword = args.keyword if args.keyword else "対象の物体"
    keyword_feedback = feedback_data.get(keyword, [])
    # 重複排除して最新の10件を取得
    keyword_feedback = list(dict.fromkeys(keyword_feedback))[-10:]
    
    if keyword_feedback:
        print(f"📖 過去の不合格理由（教訓）を {len(keyword_feedback)} 件読み込みました。プロンプトに注入します。")
    else:
        print(f"📖 過去の不合格理由（教訓）はありません。新規評価を行います。")
        
    print(f"🚀 自動アノテーションを開始します。対象画像: {len(image_paths)}枚\n")
    
    results_summary = {}

    for i, path in enumerate(image_paths):
        filename = os.path.basename(path)
        
        # 破損画像やサイズエラーのファイルを評価前に弾く
        if not is_valid_image_file(path):
            print(f"⚠️ スキップ (ファイル破損または無効な画像ファイル): {filename}")
            continue
        
        # ファイル名からキーワードを推測（例：「ウルトラマン_ノア_1.jpg」 -> 「ウルトラマン_ノア」）
        if args.keyword:
            file_keyword = args.keyword
        elif "_" in filename:
            file_keyword = filename.rsplit("_", 1)[0]
        else:
            file_keyword = keyword
            
        # Geminiで判定 (フィードバック履歴を渡す)
        result = analyze_image(path, file_keyword, feedback_history=keyword_feedback)
        
        # 判定結果をもとにファイルを自動仕分け
        if result["is_valid"]:
            # キーワード専用の隔離フォルダを作成
            keyword_valid_dir = os.path.join(valid_dir, file_keyword)
            os.makedirs(keyword_valid_dir, exist_ok=True)
            
            dest_path = os.path.join(keyword_valid_dir, filename)
            shutil.copy(path, dest_path)
            print(f"  🟢 【合格】 -> {keyword_valid_dir} に保存しました。")
            print(f"     [理由]: {result['reason']} (確信度: {result['confidence_score']})\n")
            
            # dataset_info.json の更新
            update_dataset_info(keyword_valid_dir, file_keyword, filename, result["confidence_score"])
        else:
            dest_path = os.path.join(trash_dir, filename)
            shutil.copy(path, dest_path)
            print(f"  🔴 【不合格】 -> {trash_dir}（ゴミ箱）に隔離しました。")
            print(f"     [理由]: {result['reason']}\n")
            
            # 不合格の「具体的な理由」をフィードバック履歴に追加 (APIエラー等のシステム的な失敗は除く)
            reason = result.get("reason", "")
            if reason and not reason.startswith("APIエラー"):
                if file_keyword not in feedback_data:
                    feedback_data[file_keyword] = []
                if reason not in feedback_data[file_keyword]:
                    feedback_data[file_keyword].append(reason)
                    print(f"  📝 反省ログに教訓を追加しました: \"{reason}\"")
            
        results_summary[filename] = result

        # 最後の画像以外はAPIの制限回避のために待機する
        if i < len(image_paths) - 1:
            print("⏳ APIの制限（1分間に4回制限など）を回避するため、15秒間待機します...")
            time.sleep(15)

    # 既存のサマリーファイルがあれば読み込んでマージする
    summary_path = "data/dataset/annotation_summary.json"
    existing_summary = {}
    if os.path.exists(summary_path):
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                existing_summary = json.load(f)
        except Exception:
            pass
            
    existing_summary.update(results_summary)
    
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(existing_summary, f, indent=4, ensure_ascii=False)
        
    # フィードバックログの保存
    try:
        with open(feedback_path, "w", encoding="utf-8") as f:
            json.dump(feedback_data, f, indent=4, ensure_ascii=False)
    except Exception as e:
        print(f"⚠️ feedback_history.json の書き込みに失敗しました: {e}")
        
    print(f"✨ すべての処理が完了しました！")
    print(f"   📊 判定結果ログ: {summary_path}")
    print(f"   📚 自己進化用反省ログ: {feedback_path}")
    st_valid_target = valid_dir + "/"
    print(f"   🟢 合格データ隔離先: {st_valid_target}")
    print(f"   🔴 隔離データ: {trash_dir}")

if __name__ == "__main__":
    main()