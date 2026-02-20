from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv

load_dotenv()

model1 = HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-R1-0528", task="text-generation",provider="auto",
    max_new_tokens=128)

model = ChatHuggingFace(llm = model1)

parser = JsonOutputParser()

template = PromptTemplate(template="Give me the name, age and city of ficitional person\n{format_instruction}",input_variables=[]
                        ,partial_variables={'format_instruction':parser.get_format_instructions()})


prompt = template.format()

chain = template | model | parser

result = chain.invoke({})

# result = model.invoke(prompt)

# final = parser.parse(result.content)

print(result)