class Solution:
    def lengthOfLongestSubstring(self, s: str) -> int:
        char_index = {}
        max_length = 0
        start = 0
        
        for end in range(len(s)):
            char = s[end]
            
            # If character is already in the current window, move start pointer
            if char in char_index and char_index[char] >= start:
                start = char_index[char] + 1
            
            # Update the character's latest index
            char_index[char] = end
            
            # Update max length
            max_length = max(max_length, end - start + 1)
        
        return max_length