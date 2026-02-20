from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader('Education_System_Overview.pdf')


doc = loader.load()

splitter = CharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=0,
    keep_separator=''
)

result = splitter.split_documents(doc)

print(result[0].page_content)