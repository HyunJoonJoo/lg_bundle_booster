# =============================================================================
# RAG Pipeline for Bundle Booster Dashboard (LangChain Version)
# =============================================================================
# 목적: LangChain + ChromaDB 기반 RAG 시스템 (Azure OpenAI)
# 작성일: 2025-10-12
# 업데이트: 2025-10-15 (Bundle Score 로직 반영)
# =============================================================================

import pandas as pd
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Optional
import streamlit as st
import time
import os
import re
import sys
import numpy as np

# ⭐ Load environment variables FIRST
from dotenv import load_dotenv

# Get script directory
SCRIPT_DIR = Path(__file__).parent.absolute()
ENV_PATH = SCRIPT_DIR / '.env'

print("\n" + "="*80)
print("🔧 RAG PIPELINE - ENVIRONMENT SETUP")
print("="*80)
print(f"📂 Script directory: {SCRIPT_DIR}")
print(f"📄 .env path: {ENV_PATH}")

if ENV_PATH.exists():
    print(f"✅ .env file found")
    load_dotenv(dotenv_path=ENV_PATH, override=True)
else:
    print(f"⚠️ .env file NOT found, using system environment")
    load_dotenv(override=True)

# Verify API key
api_key = os.getenv('AZURE_OPENAI_API_KEY')
endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")

print(f"\n📊 API Configuration:")
print(f"   Endpoint: {'✅ SET' if endpoint else '❌ NOT SET'}")
print(f"   API Key: {'✅ SET (' + api_key[:20] + '...)' if api_key else '❌ NOT SET'}")
print("="*80 + "\n")

# ⭐ ChromaDB 직접 임포트 추가
import chromadb

# LangChain 임포트
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain.prompts import PromptTemplate

print("="*80)
print("✅ LangChain RAG System Loaded (Azure + Bundle Score)")
print("="*80 + "\n")

# LLM 설정 (환경 변수에서 읽기)
# api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-05-01-preview")
# chat_deployment = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-5")
# embed_deployment = os.getenv("AZURE_OPENAI_EMBED_DEPLOYMENT", "text-embedding-3-large")

api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview")
chat_deployment = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4.1")
embed_deployment = os.getenv("AZURE_OPENAI_EMBED_DEPLOYMENT", "text-embedding-3-large")

# =============================================================================
# Section 0: Vector Store 생성 및 로드 (OPTIMIZED VERSION)
# =============================================================================

CHROMA_DIR = Path("./chroma_db")

@st.cache_resource
def create_or_load_vectorstore(
    csv_path: str, 
    api_key: str,
    endpoint: str,
    api_version: str,
    embed_deployment: str
):
    """
    CSV를 임베딩하여 ChromaDB Vector Store 생성 또는 로드 (OPTIMIZED)
    
    ⭐ Optimizations:
    1. Aggressive filtering (Lift >= 1.5, Confidence >= 5%, Support >= 0.01%)
    2. Larger batch size (100 instead of 50)
    3. No sleep between batches
    4. Real-time progress reporting
    5. Bundle Score metrics included
    """
    try:
        print("\n" + "="*80)
        print("🔧 VECTOR STORE INITIALIZATION (OPTIMIZED + Bundle Score)")
        print("="*80)
        
        embeddings = AzureOpenAIEmbeddings(
            azure_endpoint=endpoint,
            api_key=api_key,
            api_version=api_version,
            azure_deployment=embed_deployment
        )
        
        # 기존 DB가 있으면 로드
        if CHROMA_DIR.exists() and len(list(CHROMA_DIR.glob("*"))) > 0:
            try:
                print(f"📂 Found existing vector store at {CHROMA_DIR}")
                vectorstore = Chroma(
                    persist_directory=str(CHROMA_DIR),
                    embedding_function=embeddings
                )
                doc_count = vectorstore._collection.count()
                print(f"✅ Loaded existing DB: {doc_count:,} documents")
                print("="*80 + "\n")
                return vectorstore
            except Exception as e:
                print(f"⚠️ DB load failed: {str(e)}, recreating...")
                import shutil
                shutil.rmtree(CHROMA_DIR)
                time.sleep(2)
        
        # ========== CSV 데이터 로드 및 AGGRESSIVE 필터링 ==========
        print(f"\n🔧 Loading CSV from {csv_path}...")
        df = pd.read_csv(csv_path, low_memory=False)
        original_count = len(df)
        print(f"📊 Total CSV rows: {original_count:,}")
        
        # ⭐ OPTIMIZATION 1: 강력한 필터링
        print(f"\n🔍 Applying quality filters...")
        df = df[
            (df['Analysis_Type'] == 'Lv4→Lv4') &  # Product detail level only
            (df['Lift'] >= 1.5) &                  # ⭐ Strong association only
            (df['Confidence'] >= 0.05) &           # ⭐ Minimum 5% confidence
            (df['Support'] >= 0.0001)              # ⭐ Minimum support
        ].reset_index(drop=True)
        
        filtered_count = len(df)
        reduction_pct = (1 - filtered_count/original_count) * 100
        
        print(f"✅ Filtered results:")
        print(f"   Original: {original_count:,} rows")
        print(f"   Filtered: {filtered_count:,} rows")
        print(f"   Reduction: {reduction_pct:.1f}%")
        print(f"   Quality: Only strong associations (Lift≥1.5, Conf≥5%)")
        
        # CSV 각 행을 텍스트 문서로 변환
        documents = []
        metadatas = []
        
        print(f"\n📝 Converting rows to documents...")
        start_time = time.time()
        
        for df_idx in range(len(df)):
            row = df.iloc[df_idx]
            
            # 정확한 컬럼명 사용
            base_net_sales = row.get('Base_Net_Sales', 0)
            base_sales_qty = row.get('Base_Sales_Qty', 0)
            base_asp = base_net_sales / base_sales_qty if base_sales_qty > 0 else 0
            
            rec_net_sales = row.get('Rec_Net_Sales', 0)
            rec_sales_qty = row.get('Rec_Sales_Qty', 0)
            rec_asp = rec_net_sales / rec_sales_qty if rec_sales_qty > 0 else 0
            
            # ⭐ 텍스트 생성 (Bundle Score 포함)
            text = f"""
Association Rule #{df_idx + 1}

MARKET SCOPE:
- Analysis Target: {row.get('Analysis_Target', 'N/A')}
- Target Value: {row.get('Target_Value', 'N/A')}
- Analysis Type: {row.get('Analysis_Type', 'N/A')}

BASE PRODUCT:
- Product Type: {row.get('Base_Type', 'N/A')}
- Category (Lv1): {row.get('Base_Lv1', 'N/A')}
- Category (Lv2): {row.get('Base_Lv2', 'N/A')}
- Category (Lv3): {row.get('Base_Lv3', 'N/A')}
- Category (Lv4): {row.get('Base_Lv4', 'N/A')}
- Model: {row.get('Base_Model', 'N/A')}

Base Financial Metrics:
- Net Sales: ${base_net_sales:,.0f}
- Sales Qty: {base_sales_qty:,.0f}
- ASP: ${base_asp:,.0f}
- Marginal Profit: ${row.get('Base_Marginal_Profit', 0):,.0f}
- Operating Income: ${row.get('Base_Operating_Income', 0):,.0f}
- MP%: {row.get('Base_MP', 0):.1%}
- COI%: {row.get('Base_COI', 0):.1%}

Base Traffic Metrics:
- PDP Views: {row.get('Base_PDP', 0):,.0f}
- ATC Actions: {row.get('Base_ATC', 0):,.0f}
- Orders: {row.get('Base_Order_Qty', 0):,.0f}
- CVR (PDP to Order): {row.get('Base_CVR-PDP', 0):.2%}
- CVR (ATC to Order): {row.get('Base_CVR-ATC', 0):.2%}

RECOMMENDED PRODUCT:
- Product Type: {row.get('Rec_Type', 'N/A')}
- Category (Lv1): {row.get('Rec_Lv1', 'N/A')}
- Category (Lv2): {row.get('Rec_Lv2', 'N/A')}
- Category (Lv3): {row.get('Rec_Lv3', 'N/A')}
- Category (Lv4): {row.get('Rec_Lv4', 'N/A')}
- Model: {row.get('Rec_Model', 'N/A')}

Rec Financial Metrics:
- Net Sales: ${rec_net_sales:,.0f}
- Sales Qty: {rec_sales_qty:,.0f}
- ASP: ${rec_asp:,.0f}
- Marginal Profit: ${row.get('Rec_Marginal_Profit', 0):,.0f}
- Operating Income: ${row.get('Rec_Operating_Income', 0):,.0f}
- MP%: {row.get('Rec_MP', 0):.1%}
- COI%: {row.get('Rec_COI', 0):.1%}

Rec Traffic Metrics:
- PDP Views: {row.get('Rec_PDP', 0):,.0f}
- ATC Actions: {row.get('Rec_ATC', 0):,.0f}
- Orders: {row.get('Rec_Order_Qty', 0):,.0f}
- CVR (PDP to Order): {row.get('Rec_CVR-PDP', 0):.2%}
- CVR (ATC to Order): {row.get('Rec_CVR-ATC', 0):.2%}

ASSOCIATION STRENGTH:
- Support: {row.get('Support', 0):.4f}
- Confidence: {row.get('Confidence', 0):.1%}
- Lift: {row.get('Lift', 0):.2f}x
- Lift × Confidence Score: {row.get('Lift_Conf_Score', 0):.2f}

BUNDLE PERFORMANCE METRICS:
- Bundle Score: {row.get('Bundle_Score', 0):.4f}
- Bundle Rank: {row.get('Bundle_Rank', 'N/A')}
- Optimal Discount: {row.get('Optimal_Discount', 0):.1%}
- ROI: {row.get('ROI', 0):.2f}x
- Net Profit: ${row.get('Net_Profit', 0):,.0f}

BASELINE BUNDLE (without promotion):
- Baseline Bundle Qty: {row.get('Baseline_Bundle_Qty', 0):,.0f}
- Baseline Bundle Sales: ${row.get('Baseline_Bundle_Sales', 0):,.0f}
- Baseline Bundle MP: ${row.get('Baseline_Bundle_MP', 0):,.0f}
- Baseline Bundle COI: ${row.get('Baseline_Bundle_COI', 0):,.0f}

EXPECTED BUNDLE OUTCOMES (with optimal promotion):
- Expected MP%: {row.get('Exp_MP_pct', row.get('Exp_MP', 0)):.1%}
- Target MP%: {row.get('Rec_MP', 0):.1%}
- Expected Additional Sales%: {row.get('Exp_Add_Sales', row.get('Add_Sales_pct', 0)):.1%}
- Expected Additional Discount%: {row.get('Exp_Add_Disc', row.get('Exp_Discount_pct', 0)):.1%}
- Expected Total Qty: {row.get('Exp_Qty', 0):,.0f}
- Expected Total Sales: ${row.get('Exp_Sales_Amt', 0):,.0f}
- Expected Total MP: ${row.get('Exp_MP_Amt', 0):,.0f}
- Expected Discount Cost: ${row.get('Exp_Discount_Cost', 0):,.0f}
"""
            documents.append(text)
            
            # ⭐ 메타데이터 (Bundle Score 포함)
            metadatas.append({
                'analysis_target': str(row.get('Analysis_Target', '')),
                'target_value': str(row.get('Target_Value', '')),
                'analysis_type': str(row.get('Analysis_Type', '')),
                'base_model': str(row.get('Base_Model', '')),
                'base_lv1': str(row.get('Base_Lv1', '')),
                'base_lv2': str(row.get('Base_Lv2', '')),
                'base_lv3': str(row.get('Base_Lv3', '')),
                'base_lv4': str(row.get('Base_Lv4', '')),
                'rec_model': str(row.get('Rec_Model', '')),
                'rec_lv1': str(row.get('Rec_Lv1', '')),
                'rec_lv2': str(row.get('Rec_Lv2', '')),
                'rec_lv3': str(row.get('Rec_Lv3', '')),
                'rec_lv4': str(row.get('Rec_Lv4', '')),
                'lift': float(row.get('Lift', 0)),
                'confidence': float(row.get('Confidence', 0)),
                'lift_conf_score': float(row.get('Lift_Conf_Score', 0)),
                'bundle_score': float(row.get('Bundle_Score', 0)),
                'bundle_rank': float(row.get('Bundle_Rank', 0)) if pd.notna(row.get('Bundle_Rank')) else 999,
                'optimal_discount': float(row.get('Optimal_Discount', 0)),
                'roi': float(row.get('ROI', 0)) if pd.notna(row.get('ROI')) and row.get('ROI') != np.inf else 0
            })
            
            # ⭐ 진행 상황 표시 (매 500개마다)
            if (df_idx + 1) % 500 == 0:
                elapsed = time.time() - start_time
                rate = (df_idx + 1) / elapsed
                remaining = len(df) - (df_idx + 1)
                eta = remaining / rate if rate > 0 else 0
                print(f"   📝 Converting... {df_idx + 1:,}/{len(df):,} ({(df_idx+1)/len(df)*100:.1f}%) | Speed: {rate:.0f} rows/sec | ETA: {eta:.0f}s")
        
        convert_time = time.time() - start_time
        print(f"\n✅ Conversion complete in {convert_time:.1f}s")
        print(f"   Total documents: {len(documents):,}")
        
        # ========== 임베딩 시작 (OPTIMIZED WITH REAL-TIME PROGRESS) ==========
        print(f"\n" + "="*80)
        print(f"🚀 STARTING EMBEDDING PROCESS (Azure OpenAI)")
        print(f"="*80)
        
        # ⭐ OPTIMIZATION 2: Larger batch size
        batch_size = 100  # Was 50
        
        # ⭐ Time estimation
        estimated_time = len(documents) * 0.15 / 60
        print(f"📊 Embedding Configuration:")
        print(f"   Total documents: {len(documents):,}")
        print(f"   Batch size: {batch_size}")
        print(f"   Estimated time: {estimated_time:.1f} minutes")
        print(f"   Azure OpenAI Endpoint: {endpoint}")
        print(f"   Embedding Model: {embed_deployment}")
        print("")
        
        vectorstore = None
        embedding_start = time.time()
        
        total_batches = (len(documents) + batch_size - 1) // batch_size
        
        for batch_idx, i in enumerate(range(0, len(documents), batch_size), 1):
            batch_docs = documents[i:i+batch_size]
            batch_metas = metadatas[i:i+batch_size]
            
            batch_start = time.time()
            
            if vectorstore is None:
                print(f"🔧 Creating ChromaDB with first batch...")
                vectorstore = Chroma.from_texts(
                    texts=batch_docs,
                    embedding=embeddings,
                    metadatas=batch_metas,
                    persist_directory=str(CHROMA_DIR)
                )
                print(f"   ✅ ChromaDB created successfully")
            else:
                vectorstore.add_texts(texts=batch_docs, metadatas=batch_metas)
            
            batch_time = time.time() - batch_start
            
            # ⭐ 매 배치마다 진행률 출력
            current = min(i + batch_size, len(documents))
            progress = (current / len(documents)) * 100
            elapsed_total = time.time() - embedding_start
            avg_batch_time = elapsed_total / batch_idx
            remaining_batches = total_batches - batch_idx
            eta = remaining_batches * avg_batch_time
            
            print(f"🔄 Batch {batch_idx:3d}/{total_batches} | Docs: {current:5,}/{len(documents):,} ({progress:5.1f}%) | Batch: {batch_time:4.1f}s | Elapsed: {elapsed_total/60:5.1f}m | ETA: {eta/60:5.1f}m")
            
            # ⭐ OPTIMIZATION 4: No sleep (unnecessary with Azure OpenAI)
            # time.sleep(0.3)  # REMOVED
        
        embedding_time = time.time() - embedding_start
        final_count = vectorstore._collection.count()
        
        print(f"\n" + "="*80)
        print(f"✅ VECTOR STORE CREATION COMPLETE!")
        print(f"="*80)
        print(f"📊 Final Statistics:")
        print(f"   - Original CSV: {original_count:,} rows")
        print(f"   - After filtering: {filtered_count:,} rows ({reduction_pct:.1f}% reduction)")
        print(f"   - Final documents: {final_count:,}")
        print(f"   - Conversion time: {convert_time:.1f}s")
        print(f"   - Embedding time: {embedding_time:.1f}s ({embedding_time/60:.1f}m)")
        print(f"   - Total time: {(convert_time + embedding_time)/60:.1f}m")
        print(f"   - Average speed: {final_count/(embedding_time/60):.0f} docs/min")
        print(f"   - Quality filter: Lift≥1.5, Confidence≥5%, Support≥0.01%")
        print(f"   - Storage location: {CHROMA_DIR}")
        print("="*80 + "\n")
        
        return vectorstore
        
    except Exception as e:
        print(f"\n" + "="*80)
        print(f"❌ VECTOR STORE CREATION FAILED")
        print(f"="*80)
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        print("="*80 + "\n")
        return None


def update_vector_store(client, assistant_id: str, file_path: str):
    """Vector Store 업데이트"""
    try:
        print("\n" + "="*80)
        print("🔄 Vector Store 업데이트 시작...")
        print("="*80)
        
        # 기존 DB 삭제
        if CHROMA_DIR.exists():
            import shutil
            print(f"🗑️ Deleting existing vector store at {CHROMA_DIR}")
            shutil.rmtree(CHROMA_DIR)
        
        # API 키 가져오기
        api_key = os.getenv('AZURE_OPENAI_API_KEY')
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-05-01-preview")
        embed_deployment = os.getenv("AZURE_OPENAI_EMBED_DEPLOYMENT", "text-embedding-3-large")
        
        # 새로 생성
        vectorstore = create_or_load_vectorstore(file_path, api_key, endpoint, api_version, embed_deployment)
        
        if vectorstore:
            st.session_state.vectorstore = vectorstore
            
            print("\n" + "="*80)
            print("🎉 Vector Store 업데이트 완료!")
            print("="*80 + "\n")
            
            return {
                'success': True,
                'vector_store_id': 'chromadb_local',
                'message': 'Vector store updated successfully'
            }
        else:
            return {
                'success': False,
                'vector_store_id': None,
                'message': 'Failed to create vector store'
            }
            
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return {
            'success': False,
            'vector_store_id': None,
            'message': str(e)
        }


def get_current_vector_store_info(client, assistant_id: str) -> Dict:
    """Vector Store 정보 조회"""
    try:
        if 'vectorstore' in st.session_state:
            vs = st.session_state.vectorstore
            count = vs._collection.count()
            return {
                'vector_store_id': 'chromadb_local',
                'document_count': count,
                'status': 'ready'
            }
        return {'message': 'No vector store loaded'}
    except Exception as e:
        return {'error': str(e)}


# =============================================================================
# Section 1: 검색 함수
# =============================================================================

def search_associations(
    query: str,
    filters: Dict = None,
    k: int = 10
) -> str:
    """Vector Store에서 연관 규칙 검색"""
    try:
        if 'vectorstore' not in st.session_state:
            return "Vector store not initialized"
        
        vectorstore = st.session_state.vectorstore
        
        # 검색 수행
        if filters:
            results = vectorstore.similarity_search(
                query,
                k=k,
                filter=filters
            )
        else:
            results = vectorstore.similarity_search(query, k=k)
        
        # 결과 포맷팅
        if not results:
            return "No results found"
        
        formatted_results = []
        for idx, doc in enumerate(results, 1):
            formatted_results.append(f"--- Result {idx} ---\n{doc.page_content}\n")
        
        return "\n".join(formatted_results)
        
    except Exception as e:
        print(f"❌ Search error: {str(e)}")
        return f"Search failed: {str(e)}"


# =============================================================================
# Section 2: AI 인사이트 생성 (LangChain QA Chain)
# =============================================================================

# Prompt Template 정의
QA_PROMPT_TEMPLATE = """You are an expert business analyst for LG Electronics specializing in product bundling and cross-sell strategies.

Use the following context from association rules data to answer the question. If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context:
{context}

Question: {question}

Provide a comprehensive answer based on the data:"""

QA_PROMPT = PromptTemplate(
    template=QA_PROMPT_TEMPLATE,
    input_variables=["context", "question"]
)

def query_with_rag(
    query: str,
    search_filter: Dict = None,
    max_tokens: int = 500
) -> str:
    """RAG 기반 쿼리 실행 - 디버깅 강화 버전"""
    
    try:
        if 'vectorstore' not in st.session_state:
            print("❌ query_with_rag: Vector store not initialized")
            return ""
        
        print(f"\n🔍 query_with_rag DEBUGGING")
        print(f"   Query length: {len(query)} chars")
        print(f"   Filter: {search_filter}")
        print(f"   Max tokens: {max_tokens}")
        
        vectorstore = st.session_state.vectorstore
        
        # API 설정 확인
        api_key = os.getenv('AZURE_OPENAI_API_KEY')
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        # api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-05-01-preview")
        # chat_deployment = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-5")
        api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview")
        chat_deployment = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4.1")

        
        print(f"\n📡 Azure OpenAI Config:")
        print(f"   Endpoint: {endpoint[:50]}...")
        print(f"   Deployment: {chat_deployment}")
        print(f"   API Version: {api_version}")
        print(f"   API Key: {'✅ SET' if api_key else '❌ NOT SET'}")
        
        if not api_key or not endpoint:
            print("❌ Missing Azure OpenAI credentials")
            return ""
        
        # LLM 생성
        try:
            llm = AzureChatOpenAI(
                azure_endpoint=endpoint,
                api_key=api_key,
                api_version=api_version,
                azure_deployment=chat_deployment,
                temperature=1,
                max_tokens=max_tokens
            )
            print(f"✅ LLM initialized")
        except Exception as e:
            print(f"❌ LLM initialization failed: {str(e)}")
            return ""
        
        # Retriever 설정
        try:
            retriever = vectorstore.as_retriever(
                search_kwargs={"k": 10, "filter": search_filter} if search_filter else {"k": 10}
            )
            print(f"✅ Retriever configured (k=10)")
        except Exception as e:
            print(f"❌ Retriever setup failed: {str(e)}")
            return ""
        
        # 검색 테스트
        try:
            test_docs = retriever.get_relevant_documents(query)
            print(f"📄 Retrieved {len(test_docs)} documents for context")
            
            if len(test_docs) == 0:
                print(f"⚠️ WARNING: No documents retrieved for query")
                return "No relevant data found for this query."
        except Exception as e:
            print(f"❌ Document retrieval failed: {str(e)}")
            return ""
        
        # QA Chain 생성
        try:
            qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=retriever,
                return_source_documents=False,
                chain_type_kwargs={"prompt": QA_PROMPT}
            )
            print(f"✅ QA Chain created")
        except Exception as e:
            print(f"❌ QA Chain creation failed: {str(e)}")
            return ""
        
        # 쿼리 실행
        print(f"\n⚡ Executing QA Chain...")
        start_time = time.time()
        
        try:
            result = qa_chain.invoke({"query": query})
            elapsed = time.time() - start_time
            
            print(f"✅ QA Chain completed in {elapsed:.1f}s")
            print(f"   Result type: {type(result)}")
            print(f"   Result keys: {result.keys() if isinstance(result, dict) else 'N/A'}")
            
            if isinstance(result, dict) and 'result' in result:
                answer = result['result']
                print(f"   Answer length: {len(answer)} chars")
                print(f"   Answer preview: {answer[:150]}...")
                return answer
            else:
                print(f"❌ Unexpected result format: {result}")
                return ""
                
        except Exception as e:
            print(f"❌ QA Chain execution failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return ""
        
    except Exception as e:
        print(f"❌ query_with_rag error: {str(e)}")
        import traceback
        traceback.print_exc()
        return ""

# =============================================================================
# Section 3: [1] Association Map Summary
# =============================================================================

def generate_rag_category_insights(
    assistant_id: Optional[str],
    client,
    base_category: str,
    target_value: str,
    analysis_target: str = "Country",
    selected_company: str = "All",
    selected_division: str = "All",
    language: str = "English"
) -> str:
    """Category-level association insights using RAG"""
    
    print(f"\n📊 Category Insights Request:")
    print(f"   Base Category: {base_category}")
    print(f"   Target: {target_value}")
    
    # Get vectorstore
    if 'vectorstore' not in st.session_state:
        print("❌ Vector store not found")
        return ""
    
    vectorstore = st.session_state.vectorstore
    
    # Build filter
    filter_dict = {
        '$and': [
            {'base_lv4': {'$eq': base_category}},
            {'target_value': {'$eq': target_value}}
        ]
    }
    
    print(f"🔍 RAG Query Start")
    print(f"   Filter: {filter_dict}")
    print(f"   Executing query...")
    
    import time
    start_time = time.time()
    
    # Query vector store
    try:
        docs = vectorstore.similarity_search(
            query=f"Category association analysis for {base_category}",
            k=10,
            filter=filter_dict
        )
        
        elapsed = time.time() - start_time
        print(f"✅ RAG Query Complete ({elapsed:.1f}s)")
        print(f"   Retrieved {len(docs)} documents")
        
    except Exception as e:
        print(f"❌ RAG Query Failed: {str(e)}")
        return ""
    
    # ⭐ CHECK POINT 1
    if not docs or len(docs) == 0:
        print(f"⚠️ No documents found for category: {base_category}")
        return ""
    
    print(f"📄 Processing {len(docs)} documents...")
    
    # Extract associations
    associations = []
    for i, doc in enumerate(docs):
        try:
            meta = doc.metadata
            associations.append({
                'base_category': meta.get('base_lv4', ''),
                'rec_category': meta.get('rec_lv4', ''),
                'lift': meta.get('lift', 0),
                'confidence': meta.get('confidence', 0),
                'bundle_score': meta.get('bundle_score', 0)
            })
        except Exception as e:
            print(f"⚠️ Error processing doc {i}: {str(e)}")
            continue
    
    # ⭐ CHECK POINT 2
    print(f"✅ Processed {len(associations)} associations")
    
    if not associations:
        print(f"⚠️ No valid associations extracted")
        return ""
    
    # Sort and take top 5
    associations.sort(key=lambda x: x['bundle_score'], reverse=True)
    top_associations = associations[:5]
    
    print(f"🎯 Top {len(top_associations)} associations selected")
    
    # Build context
    context_parts = [
        f"Base Category: {base_category}",
        f"Market: {target_value}",
        "\nTop Associated Categories:"
    ]
    
    for i, assoc in enumerate(top_associations, 1):
        context_parts.append(
            f"{i}. {assoc['rec_category']} "
            f"(Lift: {assoc['lift']:.2f}, "
            f"Confidence: {assoc['confidence']:.1%}, "
            f"Bundle Score: {assoc['bundle_score']:.2f})"
        )
    
    context = "\n".join(context_parts)
    
    # ⭐ CHECK POINT 3
    print(f"📝 Context built: {len(context)} chars")
    print(f"Context preview:\n{context[:200]}...")
    
    # Build prompt
    prompt = f"""Analyze category associations for {base_category} in {target_value}.

Provide insights in exactly this format:

📊 Data-Driven Pattern
1️⃣ [15-20 words: State strongest associations using actual Lift metrics from the data]
2️⃣ [15-20 words: Quantify cross-sell potential with specific category names]

🏠 Market Context
1️⃣ [15-20 words: Explain WHY these associations exist in {target_value}]
2️⃣ [15-20 words: Identify external factors driving or limiting this opportunity]

💡 Strategic Implication
1️⃣ [15-20 words: Recommend portfolio balance based on data distribution]
2️⃣ [15-20 words: Suggest positioning angle for local market]

🎯 Action Plan
1️⃣ [15-20 words: Define concrete promotion tactic using Confidence data]
2️⃣ [15-20 words: Specify KPI and expected lift range]

Retrieved Data:
{context}"""

    # ⭐ CHECK POINT 4
    print(f"📤 Prompt length: {len(prompt)} chars")
    print(f"🤖 Calling OpenAI API...")
    
    # Call OpenAI
    try:
        # chat_deployment = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-5")
        chat_deployment = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4.1")        
        print(f"   Deployment: {chat_deployment}")
        print(f"   Calling create()...")
        
        response_obj = client.chat.completions.create(
            model=chat_deployment,
            messages=[
                {"role": "system", "content": "You are a retail analytics expert. Provide concise, data-driven insights."},
                {"role": "user", "content": prompt}
            ],
            temperature=1,
            max_tokens=800
        )
        
        # ⭐ CHECK POINT 5
        print(f"✅ API call completed")
        print(f"   Response object type: {type(response_obj)}")
        print(f"   Has choices: {hasattr(response_obj, 'choices')}")
        
        if not hasattr(response_obj, 'choices') or len(response_obj.choices) == 0:
            print(f"❌ No choices in response!")
            return ""
        
        response_text = response_obj.choices[0].message.content
        
        # ⭐ CHECK POINT 6 - CRITICAL!
        print(f"\n🔍 RESPONSE CHECK:")
        print(f"   Type: {type(response_text)}")
        print(f"   Is None: {response_text is None}")
        print(f"   Length: {len(response_text) if response_text else 0}")
        print(f"   First 200 chars: {repr(response_text[:200]) if response_text else 'EMPTY'}")
        
        if not response_text:
            print(f"❌❌❌ RESPONSE IS EMPTY/NONE!")
            return ""
        
        if len(response_text) == 0:
            print(f"❌❌❌ RESPONSE LENGTH IS 0!")
            return ""
        
        print(f"✅ Valid response received: {len(response_text)} chars")
        print(f"✅ Category Insights Generated")
        
        # ⭐ CHECK POINT 7 - BEFORE RETURN
        print(f"🎯 About to return: {len(response_text)} chars")
        
        return response_text
        
    except Exception as e:
        print(f"❌ OpenAI API Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return ""

# =============================================================================
# Section 4: [2] Base Product Analysis
# =============================================================================

def generate_rag_category_insights(
    assistant_id: Optional[str],
    client,
    base_category: str,
    target_value: str,
    analysis_target: str = "Country",
    selected_company: str = "All",
    selected_division: str = "All",
    language: str = "English"
) -> str:
    """
    Generate category-level association insights using RAG
    
    Args:
        assistant_id: OpenAI Assistant ID (can be None)
        client: OpenAI client instance
        base_category: Base category name (e.g., 'REFRIGERATOR')
        target_value: Country or Region name (e.g., 'US', 'North America')
        analysis_target: 'Country', 'Region', or 'Global'
        selected_company: Company filter
        selected_division: Division filter
        language: Output language
    
    Returns:
        Formatted insights string
    """
    
    print(f"\n📊 Category Insights Request:")
    print(f"   Base Category: {base_category}")
    print(f"   Target: {target_value}")
    
    # Get vectorstore from session state
    if 'vectorstore' not in st.session_state:
        print("❌ Vector store not found in session state")
        return ""
    
    vectorstore = st.session_state.vectorstore
    
    # Build query filter
    filter_dict = {
        '$and': [
            {'base_lv4': {'$eq': base_category}},
            {'target_value': {'$eq': target_value}}
        ]
    }
    
    # Add company/division filters if not "All"
    if selected_company != "All":
        filter_dict['$and'].append({'base_company': {'$eq': selected_company}})
    
    if selected_division != "All":
        filter_dict['$and'].append({'base_division': {'$eq': selected_division}})
    
    print(f"🔍 RAG Query Start")
    print(f"   Filter: {filter_dict}")
    print(f"   Executing query...")
    
    import time
    start_time = time.time()
    
    # Query vector store
    try:
        docs = vectorstore.similarity_search(
            query=f"Category association analysis for {base_category}",
            k=10,
            filter=filter_dict
        )
        
        elapsed = time.time() - start_time
        print(f"✅ RAG Query Complete ({elapsed:.1f}s)")
        print(f"   Retrieved {len(docs)} documents")
        
    except Exception as e:
        print(f"❌ RAG Query Failed: {str(e)}")
        return ""
    
    if not docs or len(docs) == 0:
        print(f"⚠️ No documents found for category: {base_category}")
        return ""
    
    # Extract data from documents
    print(f"📄 Processing {len(docs)} documents...")
    
    associations = []
    for i, doc in enumerate(docs):
        try:
            metadata = doc.metadata
            associations.append({
                'base_category': metadata.get('base_lv4', ''),
                'rec_category': metadata.get('rec_lv4', ''),
                'lift': metadata.get('lift', 0),
                'confidence': metadata.get('confidence', 0),
                'bundle_score': metadata.get('bundle_score', 0),
                'base_model': metadata.get('base_model', ''),
                'rec_model': metadata.get('rec_model', '')
            })
        except Exception as e:
            print(f"⚠️ Error processing doc {i}: {str(e)}")
            continue
    
    print(f"✅ Processed {len(associations)} associations")
    
    if not associations:
        print(f"⚠️ No valid associations extracted")
        return ""
    
    # Sort by bundle_score
    associations.sort(key=lambda x: x['bundle_score'], reverse=True)
    
    # Take top 5
    top_associations = associations[:5]
    
    print(f"🎯 Top {len(top_associations)} associations selected")
    
    # Build context for LLM
    context_parts = []
    context_parts.append(f"Base Category: {base_category}")
    context_parts.append(f"Market: {target_value}")
    context_parts.append(f"\nTop Associated Categories:")
    
    for i, assoc in enumerate(top_associations, 1):
        context_parts.append(
            f"{i}. {assoc['rec_category']} "
            f"(Lift: {assoc['lift']:.2f}, "
            f"Confidence: {assoc['confidence']:.1%}, "
            f"Bundle Score: {assoc['bundle_score']:.2f})"
        )
    
    context = "\n".join(context_parts)
    
    print(f"📝 Context built ({len(context)} chars)")
    print(f"🔍 Context preview:")
    print(context[:300] + "...")
    
    # ⭐ ORIGINAL PROMPT (EXACTLY AS PROVIDED)
    prompt = f"""Analyze category associations for {base_category} in {target_value}.

Provide insights in exactly this format:

📊 Data-Driven Pattern
1️⃣ [15-20 words: State strongest associations using actual Lift metrics from the data]
2️⃣ [15-20 words: Quantify cross-sell potential with specific category names and Lift_Conf_Score]

🏠 Market Context
1️⃣ [15-20 words: Explain WHY these associations exist (housing, climate, lifestyle in {target_value})]
2️⃣ [15-20 words: Identify external factors driving or limiting this opportunity]

💡 Strategic Implication
1️⃣ [15-20 words: Recommend portfolio balance based on data distribution]
2️⃣ [15-20 words: Suggest positioning angle for local market]

🎯 Action Plan
1️⃣ [15-20 words: Define concrete promotion tactic using Confidence data]
2️⃣ [15-20 words: Specify KPI and expected lift range]

CRITICAL: Use ONLY the retrieved association rules data. Cite specific Lift and Confidence values you find.

Retrieved Data:
{context}"""

    print(f"📤 Prompt length: {len(prompt)} chars")
    print(f"🤖 Calling OpenAI API...")
    
    # Call OpenAI API
    try:
        # chat_deployment = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-5")
        chat_deployment = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4.1")        
        response_obj = client.chat.completions.create(
            model=chat_deployment,
            messages=[
                {"role": "system", "content": "You are a retail analytics expert specializing in product bundling strategies. Provide concise, data-driven insights."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=800
        )
        
        response_text = response_obj.choices[0].message.content
        
        print(f"✅ OpenAI API Response Received")
        print(f"   Length: {len(response_text)} characters")
        print(f"   Preview: {response_text[:150]}...")
        
    except Exception as e:
        print(f"❌ OpenAI API Error: {str(e)}")
        import traceback
        print(traceback.format_exc())
        return ""
    
    # ⭐ CRITICAL DEBUG POINT
    print(f"\n🔍 FINAL CHECK in lg_rag_pipeline.py:")
    print(f"   - response_text type: {type(response_text)}")
    print(f"   - response_text length: {len(response_text) if response_text else 0}")
    print(f"   - response_text first 200 chars: {repr(response_text[:200]) if response_text else 'NONE'}")
    print(f"   - response_text is None: {response_text is None}")
    print(f"   - response_text == '': {response_text == ''}")
    
    if not response_text or len(response_text) == 0:
        print("⚠️⚠️⚠️ WARNING: Returning EMPTY response! ⚠️⚠️⚠️")
    else:
        print("✅ Returning valid response")
    
    print("✅ Category Insights Generated")
    
    return response_text


# =============================================================================
# Section 5: [3] Recommended Model Analysis
# =============================================================================

def generate_rag_bundle_insights(
    assistant_id: Optional[str],
    client,
    base_model: str,
    rec_model: str,
    target_value: str,
    selected_company: str = "All",
    selected_division: str = "All",
    language: str = "English"
) -> str:
    """번들 추천 분석"""
    
    try:
        print(f"\n🎁 Bundle Insights Request:")
        print(f"   Base: {base_model}")
        print(f"   Rec: {rec_model}")
        print(f"   Target: {target_value}")
        
        # ✅ 2개 조건: $and 사용
        search_filter = {
            "$and": [
                {"base_model": {"$eq": base_model}},
                {"rec_model": {"$eq": rec_model}}
            ]
        }
        
        query = f"""Analyze the bundle recommendation: {base_model} + {rec_model} in {target_value}.

Provide insights in this format:

💵 Profit Economics
1️⃣ [15-20 words: State Expected MP% vs Target MP% using retrieved data - is margin preserved?]
2️⃣ [15-20 words: Calculate Net Profit using Expected MP and Discount Cost from data]

🔗 Purchase Linkage
1️⃣ [15-20 words: Cite exact Lift (x multiplier), Confidence (%), and Bundle Score from retrieved data]
2️⃣ [15-20 words: Explain WHY customers buy these together (functional fit, use case)]

🎨 Bundle Design
1️⃣ [15-20 words: State Optimal Discount % from data and explain if it's competitive]
2️⃣ [15-20 words: Suggest bundle framing based on ASP gap and category fit]

🚀 Go-to-Market
1️⃣ [15-20 words: Recommend promotion strategy using ROI and Expected Additional Sales % from data]
2️⃣ [15-20 words: Propose channel and timing based on CVR and Bundle Rank]

CRITICAL: Use ONLY retrieved data. Cite Bundle Score, Bundle Rank, Optimal Discount, Expected MP%, ROI, and Net Profit."""

        result = query_with_rag(query, search_filter, max_tokens=500)
        print(f"✅ Bundle Insights Generated")
        return result
        
    except Exception as e:
        print(f"❌ Bundle insights error: {str(e)}")
        return ""


# =============================================================================
# Section 6: HTML Formatter
# =============================================================================

def format_ai_insights_html(ai_text: str) -> str:
    """AI 생성 텍스트를 HTML 형식으로 변환"""
    
    # 마크다운 제거
    ai_text = re.sub(r'\*\*([^*]+)\*\*', r'\1', ai_text)
    
    # 헤더 패턴 제거
    ai_text = re.sub(r'^(AI Summary|Summary|Analysis|Insights?):?\s*\n?', '', ai_text, flags=re.MULTILINE | re.IGNORECASE)
    
    lines = ai_text.split('\n')
    html_lines = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        # MECE 섹션 헤더 (이모지 + 제목 패턴)
        if re.match(r'^[📊🏠💡🎯💰🧭⚡💵🔗🎨🚀]\s+', line):
            html_lines.append(f'<div class="ai-summary-section" style="margin-top:16px;margin-bottom:8px;font-size:1.15rem;font-weight:700;color:#2C3E50;border-bottom:2px solid #dee2e6;padding-bottom:4px;">{line}</div>')
        
        # 넘버링 포인트 (1️⃣, 2️⃣)
        elif re.match(r'^[1-4]️⃣', line):
            html_lines.append(f'<div class="ai-summary-content" style="margin-left:12px;margin-bottom:6px;line-height:1.5;color:#495057;">{line}</div>')
        
        # 일반 텍스트
        else:
            if not any(keyword in line.lower() for keyword in ['summary', 'analysis', 'task:', 'scope:', 'system', 'dual-source', 'mece', 'strict rules', 'critical']):
                html_lines.append(f'<div class="ai-summary-content" style="margin-bottom:6px;color:#6c757d;">{line}</div>')
    
    return ''.join(html_lines)


# =============================================================================
# Section 7: 외부 컨텍스트 (선택적)
# =============================================================================

CACHE_DIR = Path("external_cache")
CACHE_DIR.mkdir(exist_ok=True)
CACHE_DURATION = timedelta(days=7)

def get_external_summary(product_pair: str, client) -> str:
    """외부 시장 트렌드 요약 (비활성화)"""
    return ""


# =============================================================================
# Backwards Compatibility
# =============================================================================

def test_assistant_connection(client, assistant_id: str) -> bool:
    """더미 함수"""
    return True


def query_assistant(client, assistant_id: str, query: str, max_tokens: int = 500) -> str:
    """더미 함수"""
    return query_with_rag(query, None, max_tokens)