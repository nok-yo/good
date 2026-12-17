# app_file.py
from __future__ import annotations

import io
import os
import datetime as dt
from typing import Tuple

import streamlit as st

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None



def _get_secret_or_env(name: str, default: str = "") -> str:
    """Streamlit Secrets를 먼저 읽고, 없으면 환경변수를 사용한다."""
    try:
        secret = st.secrets.get(name, "")
    except (FileNotFoundError, KeyError):
        secret = ""

    return str(secret or "").strip() or os.getenv(name, "").strip() or default


def _now_iso() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _init_cache() -> None:
    if "file_last_filename" not in st.session_state:
        st.session_state.file_last_filename = ""
    if "file_last_text" not in st.session_state:
        st.session_state.file_last_text = ""
    if "file_last_ai_summary" not in st.session_state:
        st.session_state.file_last_ai_summary = ""
    if "file_last_info" not in st.session_state:
        st.session_state.file_last_info = ""


def clear_file_cache() -> None:
    st.session_state.file_last_filename = ""
    st.session_state.file_last_text = ""
    st.session_state.file_last_ai_summary = ""
    st.session_state.file_last_info = ""


def _read_txt_bytes(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp949", "euc-kr", "latin-1"):
        try:
            return data.decode(enc)
        except Exception:
            pass
    return data.decode("utf-8", errors="replace")


def _read_pdf_bytes(data: bytes) -> str:
    if PdfReader is None:
        raise RuntimeError(
            "PDF 읽기 기능을 사용하려면 pypdf가 필요합니다.\n"
            "터미널에서 다음 명령을 실행하세요.\n"
            "python -m pip install pypdf"
        )

    reader = PdfReader(io.BytesIO(data))
    chunks = []

    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""

        if text.strip():
            chunks.append(f"\n\n--- [PAGE {i}] ---\n{text}")

    return "\n".join(chunks).strip()


def extract_text_from_upload(uploaded_file) -> Tuple[str, str]:
    if uploaded_file is None:
        return "", ""

    filename = uploaded_file.name or ""
    data = uploaded_file.getvalue()
    lower = filename.lower()

    if lower.endswith(".txt"):
        return filename, _read_txt_bytes(data)

    if lower.endswith(".pdf"):
        return filename, _read_pdf_bytes(data)

    raise ValueError("지원하지 않는 파일 형식입니다. txt 또는 pdf만 업로드하세요.")


def generate_ai_summary(filename: str, text: str) -> str:
    api_key = _get_secret_or_env("OPENAI_API_KEY")

    if OpenAI is None:
        return (
            "[AI 오류]\n"
            "openai 패키지가 설치되어 있지 않습니다.\n\n"
            "터미널에서 다음 명령을 실행하세요.\n"
            "python -m pip install openai"
        )

    if not api_key:
        return (
            "[AI 오류]\n"
            "OPENAI_API_KEY가 설정되어 있지 않습니다.\n"
            "로컬 .env 또는 Streamlit Cloud Secrets 설정을 확인하세요."
        )

    client = OpenAI(api_key=api_key)

    system_prompt = """\
너는 한국어 기획 기사 아이템을 설계하는 편집자다.
제공된 자료와 확인 가능한 출처를 바탕으로 구체적이고 취재 가능한 아이템을 제안한다.
원문이나 출처에 없는 사실은 추측하거나 만들어내지 않는다.
확인된 사실과 취재 제안·분석을 구분한다.
특정 기업이나 기관을 홍보하는 방향으로 치우치지 않도록 균형 있게 구성한다.
\
""".strip()

    user_prompt = f"""\
대한민국 드론 발전을 주제로 한 12회 기획 기사 시리즈 아이템을 제안해줘.

[기획 목표]
대한민국 드론 산업과 활용 분야의 현황을 살펴보고, 기술·산업·정책·안전 측면의 발전 과제를 탐색한다.
독자가 국내 드론 산업의 강점, 한계, 기회와 위험을 이해할 수 있도록 시리즈를 설계한다.

[아이템 구성 요구]
1. 총 12개의 기획 기사 아이템을 제시할 것
2. 아이템들이 하나의 시리즈로 자연스럽게 이어지도록 순서를 구성할 것
3. 정책과 제도, 기체·부품·소프트웨어 기술, 제조와 공급망, 물류·농업·건설·재난 대응 등 활용 분야, 인력과 연구개발, 안전·보안·개인정보, 해외 시장과 경쟁, 지역 산업과 실증 등을 폭넓게 검토할 것
4. 아이템끼리 주제가 겹치지 않도록 할 것
5. 실제 취재로 확인할 수 있는 질문과 취재 방향을 제시할 것
6. 특정 기업이나 기관의 홍보성 아이템으로 만들지 말 것
7. 자료가 부족하거나 사실 확인이 필요한 부분은 단정하지 말고 ‘취재 확인 필요’라고 표시할 것

[각 아이템에 포함할 항목]
- 회차
- 기사 제목(안)
- 핵심 질문
- 기획 의도와 다룰 내용
- 주요 취재 대상(기관·전문가·기업·현장 유형)
- 확인할 자료와 쟁점
- 해당 아이템의 시리즈 내 역할

[자료와 출처]
아래 제공 자료를 우선 참고해줘. 웹 검색이 가능한 경우에는 최신 자료를 확인하고, 정부·공공기관 자료, 법령과 통계, 연구기관 자료를 우선 활용해줘.
근거 자료를 활용한 경우에는 출처 링크를 함께 제시하고, 자료의 발표일과 기준 시점을 구분해줘.
확인되지 않은 수치나 사실은 넣지 말고 ‘추가 확인 필요’라고 표시해줘.

[제공 자료]
{materials}

[출력 형식]
1. 시리즈 전체 기획 방향을 2~3문장으로 제시
2. 12개 아이템을 표로 정리
3. 표 다음에 시리즈 구성에서 보완하거나 추가로 취재할 쟁점을 간단히 제시

기사 본문이나 회차별 기사 초안은 작성하지 마.\
""".strip()

    try:
        response = client.chat.completions.create(
            model=_get_secret_or_env("OPENAI_MODEL", "gpt-4.1-mini"),
            temperature=0.3,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        return response.choices[0].message.content or ""

    except Exception as e:
        return f"[AI 오류]\n{e}"


def render_file_uploader(
    label: str = "기사 파일 업로드 (txt / pdf)",
    key: str = "article_file",
    show_preview: bool = True,
    preview_height: int = 300,
) -> Tuple[str, str, str]:
    _init_cache()

    st.subheader("📄 파일 업로드")

    uploaded = st.file_uploader(label, type=["txt", "pdf"], key=key)

    col1, col2 = st.columns(2)

    with col1:
        do_ai_summary = st.button(
            "AI 요약 실행",
            use_container_width=True,
            key=f"{key}_ai_summary",
        )

    with col2:
        if st.button(
            "파일 캐시 비우기",
            use_container_width=True,
            key=f"{key}_clear_cache",
        ):
            clear_file_cache()
            st.success("파일 캐시를 비웠습니다.")
            st.rerun()

    filename = ""
    extracted_text = ""

    if uploaded is not None:
        try:
            filename, extracted_text = extract_text_from_upload(uploaded)

            if not extracted_text.strip():
                st.warning(
                    f"'{filename}'에서 텍스트를 추출하지 못했습니다. "
                    "스캔 PDF는 텍스트가 없을 수 있습니다."
                )
                return filename, "", st.session_state.file_last_ai_summary

            st.session_state.file_last_filename = filename
            st.session_state.file_last_text = extracted_text

        except Exception as e:
            st.error(f"파일 처리 오류: {e}")
            return "", "", st.session_state.file_last_ai_summary

    if st.session_state.file_last_text:
        filename = st.session_state.file_last_filename
        extracted_text = st.session_state.file_last_text

        st.caption(
            f"업로드 파일: {filename} / 추출 길이: {len(extracted_text):,}자"
        )

        if show_preview:
            edited_text = st.text_area(
                "추출된 원문 또는 편집된 원문",
                value=extracted_text,
                height=preview_height,
                key=f"{key}_preview",
            )
            st.session_state.file_last_text = edited_text
            extracted_text = edited_text

    if do_ai_summary:
        if not st.session_state.file_last_text.strip():
            st.warning("요약할 원문이 비어 있습니다.")
        else:
            with st.spinner("AI 요약 생성 중..."):
                summary = generate_ai_summary(
                    st.session_state.file_last_filename,
                    st.session_state.file_last_text,
                )

            st.session_state.file_last_ai_summary = summary
            st.session_state.file_last_info = f"AI 요약 생성 완료: {_now_iso()}"

    if st.session_state.file_last_info:
        st.success(st.session_state.file_last_info)

    if st.session_state.file_last_ai_summary:
        st.markdown("### AI 요약 결과 미리보기")
        st.text_area(
            "요약 결과",
            value=st.session_state.file_last_ai_summary,
            height=300,
            key=f"{key}_summary_preview",
        )

    return (
        st.session_state.file_last_filename,
        st.session_state.file_last_text,
        st.session_state.file_last_ai_summary,
    )
