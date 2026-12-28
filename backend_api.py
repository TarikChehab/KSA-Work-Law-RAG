from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ValidationError
from typing import List, Optional
import pandas as pd
from dotenv import load_dotenv
import os
import asyncio
import logging
import unicodedata

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder
from google import genai

# ========== تحميل المفاتيح ==========
load_dotenv()
load_dotenv("pass.env")

# عند غياب google_api_key تقرأ المكتبة GEMINI_API_KEY أو GOOGLE_API_KEY
gemini_client = genai.Client(api_key=os.getenv("google_api_key") or None)

REWRITE_MODEL = os.getenv("GEMINI_REWRITE_MODEL") or "gemini-3.5-flash-lite"
ANSWER_MODEL = os.getenv("GEMINI_ANSWER_MODEL") or "gemini-helium"

logger = logging.getLogger(__name__)

# ========== إعدادات الشبكة ==========
API_HOST = os.getenv("API_HOST", "127.0.0.1")
# "null" is the origin browsers send for a page opened from disk (frontend/index.html).
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("API_ALLOWED_ORIGINS", "null").split(",")
    if origin.strip()
]

# ========== إعداد FastAPI ==========
app = FastAPI(title="Legal RAG API", version="1.0.0")

# إضافة CORS للسماح بالاتصال من المتصفح
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# ========== Models للطلبات والردود ==========
class QueryRequest(BaseModel):
    query: str

class ArticleResponse(BaseModel):
    title: str
    article_id: str
    content: str
    part: Optional[str] = ""
    chapter: Optional[str] = ""

class AnswerResponse(BaseModel):
    question: str
    legal_answer: str
    referenced_article: str
    simplified: str

class SearchResponse(BaseModel):
    rewritten_query: str
    articles: List[ArticleResponse]
    answer: AnswerResponse
    search_type: str

class GeminiAnswer(BaseModel):
    """شكل الرد المطلوب من Gemini (structured output)"""
    question: str = Field(description="The user's question, corrected into a clear legal question, in Arabic.")
    direct_article_found: bool = Field(
        description="True only if the legal context contains text that directly answers the question."
    )
    legal_answer: str = Field(
        description="The full legal answer in Arabic, based only on the legal context. Empty if direct_article_found is false."
    )
    referenced_article: str = Field(
        description="The article number(s) the answer relies on, in Arabic. Empty if direct_article_found is false."
    )
    simplified: str = Field(
        description="A short plain-language Arabic explanation of the legal answer. Empty if direct_article_found is false."
    )

NO_ARTICLE_ANSWER = "لا توجد مادة مباشرة في النظام لهذه الحالة."
NO_ARTICLE_REFERENCE = "لا يوجد"
ANSWER_FAILED = "تعذّر توليد إجابة مكتملة، يرجى المحاولة مرة أخرى"
ANSWER_ATTEMPTS = 2

# ========== تهيئة النماذج ==========
print("🔄 جاري تحميل النماذج...")

embeddings = HuggingFaceEmbeddings(
    model_name="jinaai/jina-embeddings-v3",
    model_kwargs={"trust_remote_code": True}
)

vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

reranker = CrossEncoder(
    "Alibaba-NLP/gte-multilingual-reranker-base",
    trust_remote_code=True
)

# تحميل البيانات
df = pd.read_csv(
    "./data/nzam-3ml-combined-text-final.csv",
    dtype=str
)

print("✅ تم تحميل جميع النماذج بنجاح!")

# ========== دوال مساعدة ==========
def to_western_digits(text: str) -> str:
    """تحويل الأرقام العربية (٧٧) والفارسية (۷۷) إلى أرقام غربية (77)"""
    return "".join(str(unicodedata.decimal(char, char)) for char in text)

async def rewrite_query(query: str) -> str:
    """إعادة صياغة السؤال"""
    rewriter_prompt = f"""
You are an Arabic question rewriter assistant.
Rules:
- Rewrite the user's question into a clear and precise legal query suitable for semantic search (RAG).
- If the user clearly asks for an article number, return ONLY the number like: 25 or 1 or 123 
- If the question has a number but NOT referring to an article, ignore it
- Fix spelling mistakes silently
- Output Arabic only

السؤال:
{query}
"""
    
    response = await gemini_client.aio.models.generate_content(
        model=REWRITE_MODEL,
        contents=rewriter_prompt
    )
    return (response.text or "").strip() or query

async def search_direct_article(article_id: str) -> List[dict]:
    """البحث المباشر عن مادة محددة"""
    article_ids = df["article_id"].map(to_western_digits, na_action="ignore")
    match = df[article_ids == to_western_digits(article_id)]
    
    results = []
    if not match.empty:
        for _, row in match.iterrows():
            results.append({
                "title": row["title"],
                "article_id": row["article_id"],
                "content": f"(المادة {row['article_id']})\n{row['text']}",
                "part": row.get("part", ""),
                "chapter": row.get("chapter", "")
            })
    
    return results

async def search_semantic(query: str, k: int = 12, top_n: int = 5) -> List[dict]:
    """البحث الدلالي مع Re-ranking"""
    # البحث الأولي
    docs = await asyncio.to_thread(
        vectorstore.similarity_search,
        query,
        k=k
    )
    
    # Re-ranking
    pairs = [[query, doc.page_content] for doc in docs]
    scores = await asyncio.to_thread(reranker.predict, pairs)
    
    scored_docs = list(zip(docs, scores))
    scored_docs = sorted(scored_docs, key=lambda x: x[1], reverse=True)
    
    # أفضل النتائج
    top_docs = [doc for doc, score in scored_docs[:top_n]]
    
    results = []
    for doc in top_docs:
        meta = doc.metadata
        results.append({
            "title": meta.get("title", ""),
            "article_id": str(meta.get("article_id", "")), 
            "content": f"(المادة {meta.get('article_id')})\n{doc.page_content}",
            "part": meta.get("part", ""),
            "chapter": meta.get("chapter", "")
        })

    
    return results

def parse_answer(response_text: Optional[str], query: str) -> Optional[dict]:
    """تحويل رد Gemini إلى حقول الإجابة، أو None إذا كان الرد ناقصًا"""
    try:
        reply = GeminiAnswer.model_validate_json(response_text or "")
    except ValidationError:
        return None

    question = reply.question.strip() or query

    if not reply.direct_article_found:
        return {
            "question": question,
            "legal_answer": NO_ARTICLE_ANSWER,
            "referenced_article": NO_ARTICLE_REFERENCE,
            "simplified": NO_ARTICLE_ANSWER
        }

    answer = {
        "question": question,
        "legal_answer": reply.legal_answer.strip(),
        "referenced_article": reply.referenced_article.strip(),
        "simplified": reply.simplified.strip()
    }
    return answer if all(answer.values()) else None

async def generate_answer(query: str, articles: List[dict]) -> dict:
    """توليد الإجابة النهائية"""
    # تجهيز السياق
    context = "\n\n".join([art["content"] for art in articles])
    
    final_prompt = f"""
You are an advanced Arabic legal assistant.

Tasks:
1-Correct the user's question without changing its meaning.
2-Use only the official legal texts below when generating the answer.
3-If no legal text below directly answers the question, set direct_article_found to false.
4-Answer in Arabic only, as plain text without Markdown.

---

📚 **Legal Context:**
{context}

❓ **Original User Question:**
{query}
"""
    
    for _ in range(ANSWER_ATTEMPTS):
        response = await gemini_client.aio.models.generate_content(
            model=ANSWER_MODEL,
            contents=final_prompt,
            config={
                "response_mime_type": "application/json",
                "response_json_schema": GeminiAnswer.model_json_schema()
            }
        )
        answer = parse_answer(response.text, query)
        if answer:
            return answer

    raise HTTPException(status_code=502, detail=ANSWER_FAILED)

# ========== API Endpoints ==========
@app.get("/")
async def root():
    """الصفحة الرئيسية للـ API"""
    return {
        "message": "Legal RAG API is running! 🚀",
        "version": "1.0.0",
        "endpoints": {
            "search": "/api/search",
            "health": "/api/health"
        },
        "docs": "/docs"
    }

@app.get("/api/health")
async def health_check():
    """فحص صحة النظام"""
    return {
        "status": "healthy",
        "models_loaded": True,
        "database_records": len(df)
    }

@app.post("/api/search", response_model=SearchResponse)
async def search_legal_query(request: QueryRequest):
    """
    معالجة استعلام قانوني كامل
    
    Args:
        request: القاموس يحتوي على query (السؤال)
    
    Returns:
        نتائج البحث والإجابة الكاملة
    """
    try:
        query = request.query.strip()
        
        if not query:
            raise HTTPException(status_code=400, detail="السؤال فارغ")
        
        # 1) إعادة صياغة السؤال
        rewritten = await rewrite_query(query)
        cleaned = to_western_digits(rewritten.replace(" ", ""))
        
        # 2) تحديد نوع البحث
        articles = []
        search_type = "semantic"
        
        if cleaned.isdigit():
            # بحث مباشر
            search_type = "direct"
            articles = await search_direct_article(cleaned)
            
            if not articles:
                raise HTTPException(
                    status_code=404,
                    detail=f"المادة {cleaned} غير موجودة"
                )
        else:
            # بحث دلالي
            articles = await search_semantic(rewritten)
            
            if not articles:
                raise HTTPException(
                    status_code=404,
                    detail="لم يتم العثور على نتائج"
                )
        
        # 3) توليد الإجابة
        answer = await generate_answer(query, articles)
        
        return SearchResponse(
            rewritten_query=rewritten,
            articles=[ArticleResponse(**art) for art in articles],
            answer=AnswerResponse(**answer),
            search_type=search_type
        )
        
    except HTTPException:
        raise
    except Exception:
        logger.exception("Search request failed")
        raise HTTPException(
            status_code=500,
            detail="حدث خطأ أثناء معالجة الطلب"
        )

if __name__ == "__main__":
    import uvicorn
    print("🚀 بدء تشغيل السيرفر على http://localhost:8000")
    print("📚 وثائق API: http://localhost:8000/docs")
    uvicorn.run(app, host=API_HOST, port=8000)