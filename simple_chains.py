from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-R1-0528", task="text-generation",provider="auto",
    max_new_tokens=128)

model = ChatHuggingFace(llm = llm)

parser = StrOutputParser()

template = PromptTemplate(template="Give me name of five places visit in {place} and give me the reasons",
                          input_variables=['place'])

chain = template | model | parser

# TO visualize the chain
# chain.get_graph().print_ascii()

final = chain.invoke({'place':'India'})

print(final)