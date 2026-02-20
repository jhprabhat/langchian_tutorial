from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model1 = HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-R1-0528", task="text-generation",provider="auto",
    max_new_tokens=128)

model = ChatHuggingFace(llm = model1)

template1 = PromptTemplate(template="Write a detailed report on {topic}", input_variables = ['topic'])

template2 = PromptTemplate(template="Write a 5 line summary of the following {text}",input_variables=['text'])

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({"topic":"black hole"})

print(result)