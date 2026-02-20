from langchain_openai import ChatOpenAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv()

model1 = ChatOpenAI()

llm = HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-R1-0528", task="text-generation",provider="auto",
    max_new_tokens=128)

model2 = ChatHuggingFace(llm = llm)

prompt1 = PromptTemplate(template="Generate short and simple note from following \n{text}", input_variables=['text'])

prompt2 = PromptTemplate(template="Generate 5 short question answer from the following text \n {text}", input_variables=['text'])

prompt3 = PromptTemplate(template="Merge the provided notes and quiz in to a single document \n {notes} and {quiz}", input_variables=['notes','quiz'])

parser = StrOutputParser()

parallel_chain = RunnableParallel({'notes': prompt1 | model1 | parser,
                                   'quiz': prompt2 | model1 | parser})

merge_chain = prompt3 | model1 | parser

chain = parallel_chain | merge_chain

data = """

Linear regression analysis is used to predict the value of a variable based on the value of another variable. The variable you want to predict is called the dependent variable. The variable you are using to predict the other variable's value is called the independent variable.

This form of analysis estimates the coefficients of the linear equation, involving one or more independent variables that best predict the value of the dependent variable. Linear regression fits a straight line or surface that minimizes the discrepancies between predicted and actual output values. There are simple linear regression calculators that use a “least squares” method to discover the best-fit line for a set of paired data. You then estimate the value of X (dependent variable) from Y (independent variable).

You can perform linear regression in Microsoft Excel or use statistical software packages such as IBM SPSS® Statistics that greatly simplify the process of using linear-regression equations, linear-regression models and linear-regression formula. SPSS Statistics can be leveraged in techniques such as simple linear regression and multiple linear regression.

You can perform the linear regression method in a variety of programs and environments, including:

R linear regression.
MATLAB linear regression.
Sklearn linear regression.
Linear regression Python.
Excel linear regression.
"""

result = chain.invoke({'text': data
                       })

print(result)

print(chain.get_graph().print_ascii())

