from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatOpenAI()

parser = StrOutputParser()

prompt1 = PromptTemplate(template="Generate a detailed report on a {topic}", input_variables=['topic'])

prompt2 = PromptTemplate(template="Generate a five point summary from a given \n {text}",
                         input_variables=['text'])

chain = prompt1 | model | parser | prompt2 | model | parser

final = chain.invoke({'topic':"Aviation"})

print(final)

print(chain.get_graph().print_ascii())