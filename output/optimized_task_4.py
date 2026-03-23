from typing import List

class Solution:
    def generateParenthesis(self, n: int) -> List[str]:
        result = []
        
        def dfs(l, r, t):
            if l == n and r == n:
                result.append(t)
                return
            
            if l < n:
                dfs(l + 1, r, t + '(')
            
            if r < l:
                dfs(l, r + 1, t + ')')
        
        dfs(0, 0, '')
        return result