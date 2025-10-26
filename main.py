from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
# from langchain_classic.retrievers import MultiQueryRetriever
from langchain_openai import ChatOpenAI
from langchain_classic.chains.llm import LLMChain
from langchain_core.prompts import PromptTemplate
import streamlit as st
import tempfile
import os

# Load PDF and split into pages
# loader = PyPDFLoader("unsu.pdf")
# pages = loader.load_and_split()
# async for page in loader.alazy_load():
#     pages.append(page)
    
#제목
st.title("ChatPDF")
st.write("---")

#파일 업로드
uploaded_file = st.file_uploader("Choose PDF file", type="pdf")
st.write("---")

def pdf_to_document(uploaded_file):
    temp_dir = tempfile.TemporaryDirectory()
    temp_filepath = os.path.join(temp_dir.name, uploaded_file.name)
    with open(temp_filepath, "wb") as f:
        f.write(uploaded_file.getvalue())
    loader = PyPDFLoader(temp_filepath)
    pages = loader.load_and_split()
    return pages

#업로드 되면 동작하는 코드
if uploaded_file is not None:
    pages = pdf_to_document(uploaded_file)
    
    text_splitter = RecursiveCharacterTextSplitter(
        # Set a really small chunk size, just to show.
        chunk_size=300,
        chunk_overlap=20,
        length_function=len,
        is_separator_regex=False,
    )

    texts = text_splitter.split_documents(pages)

# embedding
# from langchain.embeddings import OpenAIEmbeddings
# embeddings_model = OpenAIEmbeddings(model="text-embedding-3-large")
    embeddings_model = OpenAIEmbeddings()

# load it into Chroma
    db = Chroma.from_documents(texts, embeddings_model)

# multi query retriever
    #Question
    st.header("PDF에게 질문해보세요!!")
    question = st.text_input('질문을 입력하세요')
    
    if st.button('질문하기'):
        with st.spinner('Wait for it...'):
            llm = ChatOpenAI(temperature=0, model="gpt-3.5-turbo")
# retriever_from_llm = MultiQueryRetriever.from_llm(
#     retriever=db.as_retriever(), llm=llm
# )

# docs = retriever_from_llm.invoke(question)
# print(f"문서 개수: {len(docs)}")
# for doc in docs:
#     print(f"문서 내용: {doc.page_content}\n\n")

# Replacement for RetrievalQA (which may be removed in this langchain version).
# We do an explicit retrieve -> build context -> call LLM pattern.
            retriever = db.as_retriever()

# Try common retriever method names depending on installed package API
            if hasattr(retriever, "get_relevant_documents"):
                docs = retriever.get_relevant_documents(question)
            elif hasattr(retriever, "retrieve"):
                docs = retriever.retrieve(question)
            elif hasattr(retriever, "invoke"):
                docs = retriever.invoke(question)
            else:
                raise RuntimeError("Retriever does not expose a known sync retrieval method. Check retriever object methods: " + ",".join([m for m in dir(retriever) if not m.startswith('_')]))

            # Limit number/length of documents to avoid exceeding model context window
            max_docs = 5
            context = "\n\n".join(d.page_content for d in docs[:max_docs])

            prompt = PromptTemplate(
                input_variables=["context", "question"],
                template=(
                    "다음 문서 정보를 참고해 질문에 답하세요.\n\n"
                    "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
                ),
            )

            llm_chain = LLMChain(llm=llm, prompt=prompt)

            # LLMChain may return a dict (invoke) or str (run) depending on implementation
            if hasattr(llm_chain, "invoke"):
                out = llm_chain.invoke({"context": context, "question": question})
                answer = out["text"] if isinstance(out, dict) and "text" in out else str(out)
            else:
                answer = llm_chain.run({"context": context, "question": question})

            st.write(answer)
# print(answer)