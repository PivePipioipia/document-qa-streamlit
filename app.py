import os
import streamlit as st
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama
from dotenv import load_dotenv

# Load biến môi trường từ .env
load_dotenv()

# Tạo thư mục lưu file tải lên
if os.path.exists("uploaded_docs") and not os.path.isdir("uploaded_docs"):
    os.remove("uploaded_docs")
if not os.path.exists("uploaded_docs"):
    os.makedirs("uploaded_docs")


@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="keepitreal/vietnamese-sbert")


def create_vectorstore(file_path):
    loader = TextLoader(file_path, encoding='utf-8')
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200,
        separators=["\n\n", "\n", "Điều", ".", " ", ""]
    )
    docs = splitter.split_documents(documents)
    vectordb = Chroma.from_documents(
        docs,
        embedding=load_embeddings(),
        persist_directory="db"
    )
    vectordb.persist()
    return vectordb


def load_vectorstore():
    return Chroma(persist_directory="db", embedding_function=load_embeddings())


# Giao diện người dùng
st.set_page_config(page_title="Hỏi Đáp Luật Bảo Vệ Dữ Liệu Cá Nhân")
st.title("📚 Hệ Thống Hỏi Đáp Luật Bảo Vệ Dữ Liệu Cá Nhân")

# Chọn chế độ
selected_mode = st.selectbox("Chọn chế độ:", ["Tạo mới vectorstore", "Dùng vectorstore đã có"])

# Tải file luật
uploaded_file = st.file_uploader("Tải lên file luật (.txt)", type=["txt"])

# Xử lý tạo vectorstore mới
if uploaded_file is not None and selected_mode == "Tạo mới vectorstore":
    file_path = os.path.join("uploaded_docs", uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.success(f"Đã tải file: {uploaded_file.name}")

    with st.spinner("Đang tạo vectorstore, vui lòng chờ..."):
        vectordb = create_vectorstore(file_path)
    st.success("✅ Tạo vectorstore thành công! Bây giờ bạn có thể chuyển sang chế độ 'Dùng vectorstore đã có' để hỏi.")

# Hỏi đáp
if selected_mode == "Dùng vectorstore đã có":
    query = st.text_input("Nhập câu hỏi:")
    if query:
        # 👉 Ép prompt yêu cầu trả lời bằng tiếng Việt
        prompt = f"Hãy trả lời câu hỏi sau bằng tiếng Việt một cách rõ ràng và súc tích: {query}"

        db = load_vectorstore()
        llm = Ollama(model="gemma:2b")
        chain = RetrievalQA.from_chain_type(llm=llm, retriever=db.as_retriever())

        with st.spinner("Đang truy vấn..."):
            result = chain.run(prompt)

        st.success("✅ Trả lời:")
        st.write(result)
