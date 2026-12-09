import os
import json
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
import requests
from google import genai
from google.genai import types
from pydantic import BaseModel, Field


class WeatherItem(BaseModel):
    title: str = Field(description="서울 오늘 날씨 요약 제목 (예: 서울 맑음, 최저 3도·최고 12도). 반드시 명사/명사구로 끝맺음.")
    text: str = Field(description="서울 오늘 기온, 강수 확률, 체감/특이사항 등 3문장 내외. 모든 문장은 명사/명사구로 끝맺음. 링크나 배경 설명 금지.")


class NewsItem(BaseModel):
    title: str = Field(description="핵심 이슈 헤드라인 (25자 이내, 명사/명사구로 끝맺음)")
    text: str = Field(description="지난 24시간 여러 언론사 보도를 종합한 핵심 사실 3문장. 모든 문장을 '~함', '~임', '~전망', '~발표', '~기록' 등 명사형으로 끝맺음. 배경 설명, 링크, 줄바꿈 문단 없음.")


class DailyNewsData(BaseModel):
    weather: WeatherItem
    politics: list[NewsItem] = Field(description="정치 & 외교 핵심 뉴스 정확히 2건", min_length=2, max_length=2)
    economy: list[NewsItem] = Field(description="경제 핵심 뉴스 정확히 2건", min_length=2, max_length=2)
    society: list[NewsItem] = Field(description="사회 & 사건사고 핵심 뉴스 정확히 2건", min_length=2, max_length=2)


def fetch_seoul_weather() -> str:
    url = (
        "https://api.open-meteo.com/v1/forecast"
        "?latitude=37.5665&longitude=126.9780"
        "&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,wind_speed_10m_max"
        "&timezone=Asia%2FSeoul&forecast_days=1"
    )
    try:
        res = requests.get(url, timeout=15)
        res.raise_for_status()
        d = res.json().get("daily", {})
        return json.dumps(d, ensure_ascii=False)
    except Exception as e:
        return f"날씨 API 조회 실패: {e}"


def fetch_google_news_rss(query: str, limit: int = 12) -> list[dict]:
    encoded = urllib.parse.quote(f"{query} when:1d")
    url = f"https://news.google.com/rss/search?q={encoded}&hl=ko&gl=KR&ceid=KR:ko"
    items = []
    try:
        res = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        res.raise_for_status()
        root = ET.fromstring(res.text)
        for item in root.findall("./channel/item")[:limit]:
            title = item.findtext("title") or ""
            pub_date = item.findtext("pubDate") or ""
            source = item.findtext("source") or ""
            items.append({"title": title, "source": source, "pubDate": pub_date})
    except Exception as e:
        items.append({"error": str(e)})
    return items


def main():
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    kst = timezone(timedelta(hours=9))
    now_kst = datetime.now(kst)
    today_key = now_kst.strftime("%Y-%m-%d")

    weather_raw = fetch_seoul_weather()
    news_raw = {
        "정치_외교": fetch_google_news_rss("한국 정치 대통령 국회 외교", limit=15),
        "경제": fetch_google_news_rss("한국 경제 코스피 환율 기업 금리", limit=15),
        "사회_사건사고": fetch_google_news_rss("한국 사회 사건 사고 검찰 법원", limit=15),
    }

    client = genai.Client(api_key=api_key)

    prompt = f"""
기준 시각: {now_kst.strftime("%Y-%m-%d %H:%M")} (KST)

아래 제공된 서울 기상 데이터와 지난 24시간 한국 주요 언론사 뉴스 목록을 종합하여 오늘의 데일리 뉴스 JSON을 작성하라.

[엄격한 작성 규칙]
1. 구성:
   - weather: 서울 오늘 날씨 1건
   - politics: 정치 & 외교 핵심 이슈 2건
   - economy: 경제 핵심 이슈 2건
   - society: 사회 & 사건사고 핵심 이슈 2건
2. 기사 선정 기준:
   - 지난 24시간 동안 여러 언론사가 공통으로 비중 있게 다룬 가장 중요한 뉴스를 선별할 것.
   - 동일 사안에 대한 여러 언론사 보도 내용을 하나로 종합할 것.
3. 문체 및 분량 규칙 (매우 중요):
   - 각 항목의 text는 정확히 3문장 내외로 작성할 것.
   - 제목(title)과 본문(text)의 모든 문장은 반드시 명사 또는 명사형 어미('~함', '~임', '~기록', '~예정', '~발표', '~전망', '~추진', '~주의', '~가능성' 등)로 끝맺을 것. ('~다.', '~요.' 절대 금지)
   - 배경 설명, 부연 해설, URL 링크, 출처 표기, 줄바꿈(\\n) 문단 구분을 절대 넣지 말고 핵심 사실만 간결하게 이어 쓸 것.

[서울 기상청/Open-Meteo 데이터]
{weather_raw}

[최근 24시간 언론사별 헤드라인 데이터]
{json.dumps(news_raw, ensure_ascii=False)}
"""

    models_to_try = ["gemini-3.5-flash-lite", "gemini-3-flash-preview", "gemini-3.5-flash"]
    response = None
    last_err = None

    for model_name in models_to_try:
        try:
            print(f"모델 시도 중: {model_name}")
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=DailyNewsData,
                    temperature=0.2,
                ),
            )
            break
        except Exception as e:
            print(f"[{model_name}] 실패: {e}")
            last_err = e

    if response is None:
        raise RuntimeError(f"모든 모델 호출 실패. 마지막 오류: {last_err}")

    parsed = json.loads(response.text)

    data_path = "data.json"
    if os.path.exists(data_path):
        with open(data_path, "r", encoding="utf-8") as f:
            all_data = json.load(f)
    else:
        all_data = {}

    all_data[today_key] = parsed
    sorted_data = dict(sorted(all_data.items()))

    with open(data_path, "w", encoding="utf-8") as f:
        json.dump(sorted_data, f, ensure_ascii=False, indent=2)

    print(f"[{today_key}] data.json 업데이트 완료")


if __name__ == "__main__":
    main()
