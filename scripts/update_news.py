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
    summary: str = Field(
        description=(
            "서울 오늘 날씨를 한 줄로 요약한 문자열. "
            "반드시 '서울 · 날씨상태 · 최저 O° / 최고 O° (체감 O°~O°) · 오전 날씨 / 오후 날씨' 형식으로만 작성 "
            "(예: 서울 · 맑음 · 최저 2° / 최고 12° (체감 1°~11°) · 오전 맑음 / 오후 구름 많음). "
            "설명 문장이나 조언 절대 금지."
        )
    )


class NewsItem(BaseModel):
    title: str = Field(description="핵심 이슈 헤드라인 (25자 이내, 순수 명사/명사구로 끝맺음)")
    text: str = Field(
        description=(
            "제목(title)을 첫 문장에서 그대로 반복하지 말고, "
            "① 사건·이슈가 불거진 사전 배경과 구체적 경위(언제·어디서·무엇을·왜), "
            "② 핵심 수치·사실·양측 입장, "
            "③ 현재 진행 상황이나 후속 조치를 담은 3~4문장. "
            "모든 문장의 끝은 '~함', '~임', '~됨' 같은 서술어 어미 대신 반드시 순수 명사 또는 명사구로 딱 끊어서 끝맺음 "
            "(예: '이목 집중', '검찰 송치 예정', '공개 의결', '1조 2,000억 원 순매도', '표결 추진', '긴급 체포'). "
            "상투적 마무리 문장 절대 금지."
        )
    )


class DailyNewsData(BaseModel):
    weather: WeatherItem
    politics: list[NewsItem] = Field(description="정치 & 외교 핵심 뉴스 정확히 2건", min_length=2, max_length=2)
    economy: list[NewsItem] = Field(description="경제 핵심 뉴스 정확히 2건", min_length=2, max_length=2)
    society: list[NewsItem] = Field(description="사회 & 사건사고 핵심 뉴스 정확히 2건", min_length=2, max_length=2)


def fetch_seoul_weather() -> str:
    url = (
        "https://api.open-meteo.com/v1/forecast"
        "?latitude=37.5665&longitude=126.9780"
        "&hourly=weather_code"
        "&daily=weather_code,temperature_2m_max,temperature_2m_min,apparent_temperature_max,apparent_temperature_min"
        "&timezone=Asia%2FSeoul&forecast_days=1"
    )
    try:
        res = requests.get(url, timeout=15)
        res.raise_for_status()
        data = res.json()
        hourly = data.get("hourly", {})
        daily = data.get("daily", {})
        summary = {
            "daily": daily,
            "am_09_weather_code": (hourly.get("weather_code") or [None] * 24)[9],
            "pm_15_weather_code": (hourly.get("weather_code") or [None] * 24)[15],
        }
        return json.dumps(summary, ensure_ascii=False)
    except Exception as e:
        return f"날씨 API 조회 실패: {e}"


def fetch_google_news_rss(query: str, limit: int = 25) -> list[dict]:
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
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY가 비어 있습니다. Settings > Secrets and variables > Actions를 확인하세요.")

    kst = timezone(timedelta(hours=9))
    now_kst = datetime.now(kst)
    today_key = now_kst.strftime("%Y-%m-%d")

    weather_raw = fetch_seoul_weather()
    news_raw = {
        "정치_외교": fetch_google_news_rss("한국 정치 대통령 국회 외교", limit=25),
        "경제": fetch_google_news_rss("한국 경제 코스피 환율 기업 금리", limit=25),
        "사회_사건사고": fetch_google_news_rss("한국 사회 주요 이슈 정책 사건 재난", limit=25),
    }

    client = genai.Client(api_key=api_key)

    prompt = f"""
기준 시각: {now_kst.strftime("%Y-%m-%d %H:%M")} (KST)

아래 제공된 서울 기상 데이터와 지난 24시간 한국 주요 언론사 뉴스 목록을 종합하여 오늘의 데일리 뉴스 JSON을 작성하라.

[엄격한 작성 규칙]
1. 구성:
   - weather: 서울 오늘 날씨 한 줄 요약 1건
   - politics: 정치 & 외교 핵심 이슈 2건
   - economy: 경제 핵심 이슈 2건
   - society: 사회 & 사건사고 핵심 이슈 2건
2. 기사 선정 기준 (매우 중요):
   - 지난 24시간 동안 여러 언론사가 공통으로 비중 있게 다룬, 전국민적 파급력이 큰 가장 중요한 톱뉴스를 선별할 것.
   - [제외 대상] 연예인·유명인 개인 스토킹, 단순 개인 간 형사재판(1심·항소심 구형 및 선고), 지역 단발성 범죄 등 사회 구조적 파급력이 낮은 지엽적 사건·재판 기사는 절대 뽑지 말 것.
   - 동일 사안에 대한 여러 언론사 보도 내용을 하나로 종합할 것.
3. 날씨(weather) 작성 규칙:
   - weather.summary 하나에 '서울 · 날씨상태 · 최저 O° / 최고 O° (체감 O°~O°) · 오전 날씨 / 오후 날씨' 형식으로만 작성할 것.
   - 기상 코드(WMO): 0=맑음, 1~3=구름 많음, 45~48=안개, 51~67=비, 71~77=눈, 80~82=소나기, 85~86=눈보라, 95~99=천둥·비.
4. 뉴스(politics/economy/society) 문체 규칙:
   - 각 뉴스 항목의 text는 3~4문장으로 작성할 것.
   - [사전 배경·맥락 필수] 독자가 제목만 보고는 알 수 없는 '사건의 발단, 범행·갈등 경위, 정책 추진 배경'을 첫 문장~둘째 문장에서 구체적 육하원칙(일시, 장소, 대상, 원인, 수치)으로 짚어줄 것.
   - [제목 반복 금지] 제목(title)에 쓴 주어와 서술 내용을 본문 첫 문장에서 그대로 다시 반복하지 말 것.
   - [순수 명사구 종결 필수] 제목(title)과 본문(text)의 모든 문장은 '~함', '~임', '~됨', '~다', '~요' 같은 용언·서술어 어미를 쓰지 말고, 반드시 순수 명사 또는 명사구로 딱 끊어 끝맺을 것.
   - [상투어 금지] "귀추가 주목됨", "흐름이 주목됨", "신중한 접근이 요구됨", "사회적 파장을 고려한 결정임", "대립이 지속될 전망임" 같은 빈껍데기 문장은 절대 쓰지 말 것.
   - URL 링크, 출처 표기, 줄바꿈(\\n) 문단 구분은 넣지 말 것.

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
