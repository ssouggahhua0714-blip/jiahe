# pdf_rag_chatbot.py
import streamlit as st
import tempfile
import os
import json
import numpy as np
from groq import Groq
from pypdf import PdfReader

# Groq 클라이언트 초기화
client = Groq(api_key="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")

# 텍스트 분할 함수
def split_text(text, chunk_size=1000, chunk_overlap=200):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - chunk_overlap
    return chunks

# 업로드된 파일 처리
def process_uploaded_file(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name
    
    try:
        reader = PdfReader(tmp_file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        
        # 텍스트 분할
        chunks = split_text(text)
        
        return chunks, text
    finally:
        os.unlink(tmp_file_path)

# 의미론적 검색
def semantic_search(query, chunks):
    query_words = set(query.lower().split())
    scored_chunks = []
    
    for i, chunk in enumerate(chunks):
        chunk_words = set(chunk.lower().split())
        score = len(query_words.intersection(chunk_words))
        scored_chunks.append((score, chunk, i))
    
    # 관련성 기준 정렬
    scored_chunks.sort(reverse=True)
    return [chunk for _, chunk, _ in scored_chunks[:3]]

# 답변 생성
def generate_response(query, relevant_chunks):
    context = "\n\n".join(relevant_chunks)
    
    prompt = f"""
    다음은 연구 논문에서 추출된 내용입니다. 이 내용을 참고하여 질문에 전문적이고 정확하게 답변해주세요.

    연구 내용:
    {context}

    질문: {query}

    지시사항:
    1. 연구 내용을 바탕으로 과학적이고 객관적인 답변을 제공하세요
    2. 연구 결과가 명시되지 않은 내용은 추측하지 마세요
    3. 한국어로 명확하고 이해하기 쉽게 답변하세요
    4. 필요한 경우 연구의 주요 발견이나 시사점을 강조하세요

    답변:
    """
    
    try:
        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.1-8b-instant",
            temperature=0.1,
            max_tokens=1024
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"답변 생성 중 오류 발생: {str(e)}"

# Streamlit 앱
def main():
    st.set_page_config(
        page_title="진로성숙도 연구 챗봇",
        page_icon="📚",
        layout="wide"
    )
    
    st.title("📚 진로성숙도 연구 챗봇")
    st.markdown("연구 논문 PDF를 업로드하면 AI가 해당 내용을 기반으로 진로성숙도 관련 질문에 답변합니다.")
    st.markdown("---")
    
    # 세션 상태 초기화
    if "history" not in st.session_state:
        st.session_state.history = []
    if "chunks" not in st.session_state:
        st.session_state.chunks = None
    if "raw_text" not in st.session_state:
        st.session_state.raw_text = None
    if "file_name" not in st.session_state:
        st.session_state.file_name = None
    
    # 사이드바 - 문서 업로드
    with st.sidebar:
        st.header("📁 연구 논문 업로드")
        uploaded_file = st.file_uploader(
            "진로성숙도 관련 PDF 논문을 업로드하세요", 
            type=['pdf'],
            help="PDF 문서를 업로드하면 AI가 해당 내용을 기반으로 답변합니다."
        )
        
        if uploaded_file and st.button("문서 분석 시작"):
            with st.spinner("문서 분석 중... 잠시만 기다려주세요."):
                chunks, raw_text = process_uploaded_file(uploaded_file)
                st.session_state.chunks = chunks
                st.session_state.raw_text = raw_text
                st.session_state.file_name = uploaded_file.name
                st.success(f"✅ 문서 분석이 완료되었습니다! ({len(chunks)}개의 텍스트 조각)")
                
                # 처리 완료 메시지 추가
                st.session_state.history.append({
                    'role': 'assistant', 
                    'content': f'📄 "{uploaded_file.name}" 문서 분석이 완료되었습니다!\n\n이제 이 연구 논문의 내용을 바탕으로 진로성숙도 관련 질문을 해주세요.'
                })
        
        st.markdown("---")
        
        # 문서 정보 표시
        if st.session_state.chunks:
            st.subheader("📊 문서 정보")
            st.write(f"**파일명:** {st.session_state.file_name}")
            st.write(f"**텍스트 조각:** {len(st.session_state.chunks)}개")
            st.write(f"**대화 기록:** {len(st.session_state.history)}개 메시지")
            
            # 문서 미리보기
            with st.expander("문서 내용 미리보기"):
                preview_text = st.session_state.raw_text[:500] + "..." if len(st.session_state.raw_text) > 500 else st.session_state.raw_text
                st.text_area("", preview_text, height=200, label_visibility="collapsed")
        
        st.markdown("---")
        st.info("""
        **📋 사용 방법:**
        1. 왼쪽에서 PDF 논문 업로드
        2. '문서 분석 시작' 버튼 클릭
        3. 아래 채팅창에서 진로성숙도 관련 질문
        4. AI가 연구 기반 답변 제공
        
        **💡 질문 예시:**
        - "이 연구에서 어떤 진로성숙도 유형이 발견되었나요?"
        - "진로성숙도에 영향을 미치는 요인은 무엇인가요?"
        - "연구 방법론은 어떻게 되나요?"
        """)

    # 메인 콘텐츠 영역
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("💬 연구 기반 챗봇")
        
        # 채팅 기록 표시
        for msg in st.session_state.history:
            with st.chat_message(msg['role']):
                st.markdown(msg['content'])
        
        # 사용자 입력
        user_input = st.chat_input("연구 내용에 대해 질문해보세요...")
        
        if user_input:
            # 사용자 메시지 추가
            st.session_state.history.append({'role': 'user', 'content': user_input})
            with st.chat_message("user"):
                st.markdown(user_input)
            
            # 응답 생성
            if st.session_state.chunks:
                with st.chat_message("assistant"):
                    with st.spinner("연구 내용을 분석 중..."):
                        # 관련 문서 검색
                        relevant_chunks = semantic_search(user_input, st.session_state.chunks)
                        # 답변 생성
                        response = generate_response(user_input, relevant_chunks)
                        
                        st.markdown(response)
                        st.session_state.history.append({'role': 'assistant', 'content': response})
                        
                        # 참고 문서 표시
                        with st.expander("🔍 참고 문헌 내용 보기"):
                            st.write("다음 연구 내용을 참고하여 답변을 생성했습니다:")
                            for i, chunk in enumerate(relevant_chunks):
                                st.markdown(f"**참고 내용 {i+1}:**")
                                st.text(chunk[:300] + "..." if len(chunk) > 300 else chunk)
                                st.markdown("---")
            else:
                warning_msg = "📁 먼저 연구 논문 PDF를 업로드하고 분석해주세요!"
                st.warning(warning_msg)
                st.session_state.history.append({'role': 'assistant', 'content': warning_msg})

    with col2:
        st.subheader("📈 연구 정보")
        
        if st.session_state.chunks:
            # 연구 통계
            st.metric("분석된 텍스트 조각", len(st.session_state.chunks))
            st.metric("총 대화 수", len(st.session_state.history))
            
            # 진로성숙도 관련 정보
            st.markdown("### 🎯 진로성숙도 주요 주제")
            topics = [
                "진로성숙도 유형",
                "영향 요인 분석", 
                "성장 궤적",
                "교육적 시사점",
                "정책 제언"
            ]
            
            for topic in topics:
                st.write(f"• {topic}")
            
            # 빠른 질문 버튼
            st.markdown("### 💡 빠른 질문")
            quick_questions = [
                "진로성숙도 유형有哪些?",
                "주요 영향 요인은?",
                "연구 방법론 설명",
                "교육적 시사점은?"
            ]
            
            for q in quick_questions:
                if st.button(q, key=f"q_{q}"):
                    st.session_state.history.append({'role': 'user', 'content': q})
                    st.rerun()
        else:
            st.info("연구 논문을 업로드하면 통계 정보가 여기에 표시됩니다.")

    # 관리 기능
    st.markdown("---")
    col_manage1, col_manage2 = st.columns(2)
    
    with col_manage1:
        if st.button("🔄 대화 기록 지우기", use_container_width=True):
            st.session_state.history = []
            st.rerun()
    
    with col_manage2:
        if st.button("📄 새 문서 업로드", use_container_width=True):
            st.session_state.chunks = None
            st.session_state.raw_text = None
            st.session_state.file_name = None
            st.session_state.history = []
            st.rerun()

    # 푸터
    st.markdown("---")
    st.caption("진로성숙도 연구 챗봇 | Groq API + Streamlit | 연구 기반 AI 상담 시스템")

if __name__ == "__main__":
    main()