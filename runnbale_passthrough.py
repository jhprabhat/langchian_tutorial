from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnablePassthrough, RunnableParallel
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI()

parser = StrOutputParser()

template1 = PromptTemplate(template="Write a joke on the topic {title} \n",input_variables=['title'])

template2 = PromptTemplate(template="Write a detsiled explaination of the joke \n {text}",input_variables=['text'])

joke_chain = RunnableSequence(template1,model,parser)


parallel_chain = RunnableParallel({'joke':RunnablePassthrough(),
                           'explaination':RunnableSequence(template2,model,parser)})

final_chain = RunnableSequence(joke_chain,parallel_chain)

print(final_chain.invoke(['Cricket']))