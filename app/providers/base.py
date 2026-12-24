#abc-> Abstract Base Class defines a contract that other classes must follow, so all LLM providers must follow generate()
#It gives us a consistent interface.

from abc import ABC, abstractmethod

class BaseLLMProvider(ABC):

    @abstractmethod
    def generate(self, prompt: str, model: str) -> str:
        """
        Generate a response using an LLM.
        
        Args:
            prompt: The input sent to the model.
            model: The model identifier.
            
        Returns:
            The generated response as a string.
        """
        pass
