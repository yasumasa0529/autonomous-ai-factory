#!/usr/bin/env python3
"""
Google Custom Search API / ddgs (DuckDuckGo Image Search) を使用して指定したキーワードの画像を自動収集するスクリプト。
"""

import os
import sys
import argparse
import requests
import logging
from ddgs import DDGS
from pathlib import Path
from dotenv import load_dotenv
from PIL import Image

# ログの設定
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# プロジェクトルートの .env ファイルを読み込む
load_dotenv()

def is_valid_image_file(path: str) -> bool:
    """Pillow を使用して画像ファイルが壊れておらず、有効であるか検証する"""
    try:
        if not os.path.exists(path):
            return False
        if os.path.getsize(path) < 1024:  # 1KB未満は壊れたファイルや無効なHTMLとみなす
            return False
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False

def download_image(url, save_dir, file_name):
    """指定されたURLから画像をダウンロードし、ローカルに保存する。"""
    try:
        # User-Agent を設定して、一部のサイトによるアクセス拒否を回避する
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        response = requests.get(url, headers=headers, timeout=10, stream=True)
        response.raise_for_status()
        
        # レスポンスの Content-Type が image/ で始まるか検証
        content_type = response.headers.get("Content-Type", "")
        if not content_type.startswith("image/"):
            print(f"スキップ (画像以外のContent-Type): {content_type} ({url})", file=sys.stderr)
            return False
        
        # 保存先ディレクトリの作成
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        file_path = save_path / file_name
        with open(file_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                
        # 画像破損およびサイズの検証
        if not is_valid_image_file(str(file_path)):
            print(f"ダウンロード失敗 (破損した画像または無効なファイル): {file_path}", file=sys.stderr)
            if file_path.exists():
                file_path.unlink()
            return False
            
        print(f"保存成功: {file_path}")
        return True
    except requests.exceptions.RequestException as e:
        print(f"ダウンロード失敗 ({url}): {e}", file=sys.stderr)
        return False
    except IOError as e:
        print(f"ファイル書き込み失敗 ({file_name}): {e}", file=sys.stderr)
        return False

def fetch_google_image_urls(query, num_results=10):
    """Google Custom Search API から画像URLの取得を試みる (403等のエラー時は例外を発生させてフォールバックを促す)"""
    api_key = os.getenv("GOOGLE_API_KEY")
    cse_id = os.getenv("GOOGLE_CSE_ID")
    
    if not api_key or not cse_id:
        raise ValueError("GOOGLE_API_KEY または GOOGLE_CSE_ID が設定されていません。")
        
    url = "https://www.googleapis.com/customsearch/v1"
    params = {
        "key": api_key,
        "cx": cse_id,
        "q": query,
        "searchType": "image",
        "num": num_results
    }
    
    response = requests.get(url, params=params, timeout=10)
    if response.status_code == 403:
        try:
            error_data = response.json()
            reason = error_data["error"]["errors"][0]["reason"]
            message = error_data["error"]["message"]
            raise PermissionError(f"Google API 403 エラー ({reason}): {message}")
        except Exception:
            raise PermissionError("Google API 403 Permission Denied (アクセス拒否)")
            
    response.raise_for_status()
    data = response.json()
    items = data.get("items", [])
    urls = [item["link"] for item in items if "link" in item]
    return urls

def fetch_fallback_image_urls(query, num_results=10):
    """DuckDuckGo が使えない場合の代替として、loremflickr から画像URLリストを取得する。"""
    # loremflickr は意味理解が弱いため、検索キーワードを「生物（live fish）」へ補正
    fallback_query = query
    if query == "魚" or query.lower() == "fish":
        fallback_query = "live fish"
        
    print(f"loremflickr から「{fallback_query}」の画像URLを取得中... (元のキーワード: 「{query}」, 件数: {num_results})")
    urls = []
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    for i in range(1, num_results + 1):
        try:
            url = f"https://loremflickr.com/640/480/{fallback_query}?lock={i}"
            response = requests.get(url, headers=headers, allow_redirects=False, timeout=10)
            if response.status_code in (301, 302):
                redirect_url = response.headers.get("Location")
                if redirect_url:
                    if redirect_url.startswith("/"):
                        redirect_url = "https://loremflickr.com" + redirect_url
                    urls.append(redirect_url)
                else:
                    urls.append(url)
            else:
                urls.append(url)
        except requests.exceptions.RequestException:
            urls.append(f"https://loremflickr.com/640/480/{fallback_query}?lock={i}")
            
    # 重複排除
    urls = list(dict.fromkeys(urls))
    print(f"{len(urls)} 件の画像URLを用意しました。")
    return urls

def fetch_duckduckgo_image_urls(query, num_results=10):
    """ddgs ライブラリを使用して DuckDuckGo から画像URLリストを取得する。"""
    print(f"DuckDuckGo (DDGS) から「{query}」の画像URLを取得中... (件数: {num_results})")
    urls = []
    try:
        with DDGS() as ddgs:
            results = ddgs.images(
                query,
                region="wt-wt",
                safesearch="moderate",
                max_results=num_results
            )
            if results:
                for r in results:
                    url = r.get('image')
                    if url:
                        urls.append(url)
    except Exception as e:
        print(f"DuckDuckGo (DDGS) 取得中にエラーが発生しました ({type(e).__name__}): {e}", file=sys.stderr)
        
    # 重複排除
    urls = list(dict.fromkeys(urls))
    print(f"{len(urls)} 件の画像URLを取得しました。")
    return urls

def main():
    parser = argparse.ArgumentParser(description="Google/DuckDuckGo Image Search から画像をダウンロードします。")
    parser.add_argument("query", type=str, help="検索する画像キーワード")
    parser.add_argument("-n", "--num", type=int, default=5, help="ダウンロードする画像件数 (デフォルト: 5)")
    parser.add_argument("-o", "--output", type=str, default="data/downloads", help="画像の保存先ディレクトリ (デフォルト: data/downloads)")
    
    args = parser.parse_args()
    
    # 1. Google Custom Search から画像URLの取得を開始
    urls = []
    try:
        print("Google Custom Search から画像取得を試みています...")
        urls = fetch_google_image_urls(args.query, num_results=args.num)
        print("Google Custom Search から画像を正常に取得しました。")
    except Exception as e:
        print(f"【警告】Google APIの制限を検知 ({type(e).__name__}): {e}。自動的にDuckDuckGoフォールバックを起動します。", file=sys.stderr)
        # 2. Googleが失敗した場合、または設定されていない場合は DuckDuckGo にフォールバック
        urls = fetch_duckduckgo_image_urls(args.query, num_results=args.num)
    
    # 3. 取得できなかった場合のフォールバック (loremflickr)
    if not urls:
        print("DuckDuckGo で画像URLを取得できなかったため、loremflickr に切り替えます。")
        urls = fetch_fallback_image_urls(args.query, num_results=args.num)
        
    if not urls:
        print("ダウンロード可能な画像URLが見つかりませんでした。")
        sys.exit(1)
        
    print(f"画像のダウンロードを開始します... 保存先: {args.output}")
    success_count = 0
    for i, url in enumerate(urls):
        # 拡張子の決定（簡易的）
        ext = ".jpg"
        if ".png" in url.lower():
            ext = ".png"
        elif ".gif" in url.lower():
            ext = ".gif"
        elif ".jpeg" in url.lower():
            ext = ".jpeg"
            
        file_name = f"{args.query.replace(' ', '_')}_{i+1}{ext}"
        if download_image(url, args.output, file_name):
            success_count += 1
            
    print(f"ダウンロード完了: {success_count}/{len(urls)} 件の画像を保存しました。")

if __name__ == "__main__":
    main()
