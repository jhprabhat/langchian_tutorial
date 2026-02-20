from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()


model1 = HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-R1-0528", task="text-generation",provider="auto",
    max_new_tokens=128)

model = ChatHuggingFace(llm = model1)

template1 = PromptTemplate(template="Write a detailed report on {topic}", input_variables = ['topic'])

template2 = PromptTemplate(template="Write a 5 line summary of the following {text}",input_variables=['text'])

prompt1 = template1.invoke({'topic':"Blackhole"})

result = model.invoke(prompt1)
prompt2 = template2.invoke({'text': result.content})
result1 = model.invoke(prompt2)

print(result1.content)
