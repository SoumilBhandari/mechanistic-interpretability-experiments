# Input check, sheet 15

Each item gives a programming task, its examples, and one call of the function. Judge only whether that call's input is one the task, as described by its text and examples, is meant to handle.

Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.

Reply with one line per item and nothing else, in the form `<item number>: IN`, `<item number>: OUT` or `<item number>: UNSURE`.

## Item 1

Write a function to find the sum of the largest contiguous sublist in the given list.

```python
assert max_sub_array_sum([-2, -3, 4, -1, -2, 1, 5, -3], 8) == 7
assert max_sub_array_sum([-3, -4, 5, -2, -3, 2, 6, -4], 8) == 8
assert max_sub_array_sum([-4, -5, 6, -3, -4, 3, 7, -5], 8) == 10
```

Call:

```python
max_sub_array_sum([-5], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 2

```python
def numerical_letter_grade(grades):
    """It is the last week of the semester and the teacher has to give the grades
    to students. The teacher has been making her own algorithm for grading.
    The only problem is, she has lost the code she used for grading.
    She has given you a list of GPAs for some students and you have to write 
    a function that can output a list of letter grades using the following table:
             GPA       |    Letter grade
              4.0                A+
            > 3.7                A 
            > 3.3                A- 
            > 3.0                B+
            > 2.7                B 
            > 2.3                B-
            > 2.0                C+
            > 1.7                C
            > 1.3                C-
            > 1.0                D+ 
            > 0.7                D 
            > 0.0                D-
              0.0                E
    """
```

```python
assert numerical_letter_grade([4.0, 3, 1.7, 2, 3.5]) == ['A+', 'B', 'C-', 'C', 'A-']
```

Call:

```python
numerical_letter_grade([1.108])
```

In contract? (IN / OUT / UNSURE):

## Item 3

Write a python function to find the minimum number of rotations (greater than 0) required to get the same string.

```python
assert find_Rotations("aaaa") == 1
assert find_Rotations("ab") == 2
assert find_Rotations("abc") == 3
```

Call:

```python
find_Rotations('jj')
```

In contract? (IN / OUT / UNSURE):

## Item 4

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(519)
```

In contract? (IN / OUT / UNSURE):

## Item 5

```python
def count_upper(s):
    """
    Given a string s, count the number of uppercase vowels in even indices.
    """
```

```python
assert count_upper('aBCdEf') == 1
assert count_upper('abcdefg') == 0
assert count_upper('dBBE') == 0
```

Call:

```python
count_upper('UdBBE')
```

In contract? (IN / OUT / UNSURE):

## Item 6

Write a function to find the longest common subsequence for the given three string sequence.

```python
assert lcs_of_three('AGGT12', '12TXAYB', '12XBA', 6, 7, 5) == 2
assert lcs_of_three('Reels', 'Reelsfor', 'ReelsforReels', 5, 8, 13) == 5 
assert lcs_of_three('abcd1e2', 'bc12ea', 'bd1ea', 7, 6, 5) == 3
```

Call:

```python
lcs_of_three('Reels', 'ReGlAsfor', 'ReelforReels', 5, 9, 12)
```

In contract? (IN / OUT / UNSURE):

## Item 7

Write a function to print check if the triangle is equilateral or not.

```python
assert check_equilateral(6,8,12)==False 
assert check_equilateral(6,6,12)==False
assert check_equilateral(6,6,6)==True
```

Call:

```python
check_equilateral(10, 6, 6)
```

In contract? (IN / OUT / UNSURE):

## Item 8

```python
def move_one_ball(arr):
    """We have an array 'arr' of N integers arr[1], arr[2], ..., arr[N].The
    numbers in the array will be randomly ordered. Your task is to determine if
    it is possible to get an array sorted in non-decreasing order by performing 
    the following operation on the given array:
        You are allowed to perform right shift operation any number of times.
    
    One right shift operation means shifting all elements of the array by one
    position in the right direction. The last element of the array will be moved to
    the starting position in the array i.e. 0th index. 

    If it is possible to obtain the sorted array by performing the above operation
    then return True else return False.
    If the given array is empty then return True.

    Note: The given list is guaranteed to have unique elements.
    """
```

```python
assert move_one_ball([3, 4, 5, 1, 2]) == True
assert move_one_ball([3, 5, 4, 1, 2]) == False
```

Call:

```python
move_one_ball([2, 3])
```

In contract? (IN / OUT / UNSURE):

## Item 9

Write a function to find the peak element in the given array.

```python
assert find_peak([1, 3, 20, 4, 1, 0], 6) == 2
assert find_peak([2, 3, 4, 5, 6], 5) == 4
assert find_peak([8, 9, 11, 12, 14, 15], 6) == 5 
```

Call:

```python
find_peak([8, 9, 9, 15], 4)
```

In contract? (IN / OUT / UNSURE):

## Item 10

```python
def minPath(grid, k):
    """
    Given a grid with N rows and N columns (N >= 2) and a positive integer k, 
    each cell of the grid contains a value. Every integer in the range [1, N * N]
    inclusive appears exactly once on the cells of the grid.

    You have to find the minimum path of length k in the grid. You can start
    from any cell, and in each step you can move to any of the neighbor cells,
    in other words, you can go to cells which share an edge with you current
    cell.
    Please note that a path of length k means visiting exactly k cells (not
    necessarily distinct).
    You CANNOT go off the grid.
    A path A (of length k) is considered less than a path B (of length k) if
    after making the ordered lists of the values on the cells that A and B go
    through (let's call them lst_A and lst_B), lst_A is lexicographically less
    than lst_B, in other words, there exist an integer index i (1 <= i <= k)
    such that lst_A[i] < lst_B[i] and for any j (1 <= j < i) we have
    lst_A[j] = lst_B[j].
    It is guaranteed that the answer is unique.
    Return an ordered list of the values on the cells that the minimum path go through.
    """
```

```python
assert minPath([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) == [1, 2, 1]
assert minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1) == [1]
```

Call:

```python
minPath([[5, 9, 3], [7, 8, 2], [4, 3, 6]], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 11

```python
def by_length(arr):
    """
    Given an array of integers, sort the integers that are between 1 and 9 inclusive,
    reverse the resulting array, and then replace each digit by its corresponding name from
    "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine".

    If the array is empty, return an empty array

    If the array has any strange number ignore it
    """
```

```python
assert by_length([2, 1, 1, 4, 5, 8, 2, 3]) == ['Eight', 'Five', 'Four', 'Three', 'Two', 'Two', 'One', 'One']
assert by_length([]) == []
assert by_length([1, -1, 55]) == ['One']
```

Call:

```python
by_length([1, 3, 5, 7, 3])
```

In contract? (IN / OUT / UNSURE):

## Item 12

Write a python function to find the maximum element in a sorted and rotated array.

```python
assert find_Max([2,3,5,6,9],0,4) == 9
assert find_Max([3,4,5,2,1],0,4) == 5
assert find_Max([1,2,3],0,2) == 3
```

Call:

```python
find_Max([1, 1, 6], 0, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 13

```python
def minPath(grid, k):
    """
    Given a grid with N rows and N columns (N >= 2) and a positive integer k, 
    each cell of the grid contains a value. Every integer in the range [1, N * N]
    inclusive appears exactly once on the cells of the grid.

    You have to find the minimum path of length k in the grid. You can start
    from any cell, and in each step you can move to any of the neighbor cells,
    in other words, you can go to cells which share an edge with you current
    cell.
    Please note that a path of length k means visiting exactly k cells (not
    necessarily distinct).
    You CANNOT go off the grid.
    A path A (of length k) is considered less than a path B (of length k) if
    after making the ordered lists of the values on the cells that A and B go
    through (let's call them lst_A and lst_B), lst_A is lexicographically less
    than lst_B, in other words, there exist an integer index i (1 <= i <= k)
    such that lst_A[i] < lst_B[i] and for any j (1 <= j < i) we have
    lst_A[j] = lst_B[j].
    It is guaranteed that the answer is unique.
    Return an ordered list of the values on the cells that the minimum path go through.
    """
```

```python
assert minPath([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) == [1, 2, 1]
assert minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1) == [1]
```

Call:

```python
minPath([[5, 9, 3, 5], [7, 8, 2], [4, 3, 6]], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 14

Write a python function to find the character made by adding all the characters of the given string.

```python
assert get_Char("abc") == "f"
assert get_Char("gfg") == "t"
assert get_Char("ab") == "c"
```

Call:

```python
get_Char('gsfggg')
```

In contract? (IN / OUT / UNSURE):

## Item 15

Write a function to find the previous palindrome of a specified number.

```python
assert previous_palindrome(99)==88
assert previous_palindrome(1221)==1111
assert previous_palindrome(120)==111
```

Call:

```python
previous_palindrome('abc')
```

In contract? (IN / OUT / UNSURE):

## Item 16

Write a function to find the maximum number of segments of lengths a, b and c that can be formed from n.

```python
assert maximum_segments(7, 5, 2, 5) == 2
assert maximum_segments(17, 2, 1, 3) == 17
assert maximum_segments(18, 16, 3, 6) == 6
```

Call:

```python
maximum_segments(7, 5, 9, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 17

Write a function to convert rgb color to hsv color.

```python
assert rgb_to_hsv(255, 255, 255)==(0, 0.0, 100.0)
assert rgb_to_hsv(0, 215, 0)==(120.0, 100.0, 84.31372549019608)
assert rgb_to_hsv(10, 215, 110)==(149.26829268292684, 95.34883720930233, 84.31372549019608)
```

Call:

```python
rgb_to_hsv(350, 1, 110)
```

In contract? (IN / OUT / UNSURE):

## Item 18

```python
def minPath(grid, k):
    """
    Given a grid with N rows and N columns (N >= 2) and a positive integer k, 
    each cell of the grid contains a value. Every integer in the range [1, N * N]
    inclusive appears exactly once on the cells of the grid.

    You have to find the minimum path of length k in the grid. You can start
    from any cell, and in each step you can move to any of the neighbor cells,
    in other words, you can go to cells which share an edge with you current
    cell.
    Please note that a path of length k means visiting exactly k cells (not
    necessarily distinct).
    You CANNOT go off the grid.
    A path A (of length k) is considered less than a path B (of length k) if
    after making the ordered lists of the values on the cells that A and B go
    through (let's call them lst_A and lst_B), lst_A is lexicographically less
    than lst_B, in other words, there exist an integer index i (1 <= i <= k)
    such that lst_A[i] < lst_B[i] and for any j (1 <= j < i) we have
    lst_A[j] = lst_B[j].
    It is guaranteed that the answer is unique.
    Return an ordered list of the values on the cells that the minimum path go through.
    """
```

```python
assert minPath([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) == [1, 2, 1]
assert minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1) == [1]
```

Call:

```python
minPath([[1, 2, 1], [4, 5, 6], [7, 8, 9]], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 19

```python
def match_parens(lst):
    '''
    You are given a list of two strings, both strings consist of open
    parentheses '(' or close parentheses ')' only.
    Your job is to check if it is possible to concatenate the two strings in
    some order, that the resulting string will be good.
    A string S is considered to be good if and only if all parentheses in S
    are balanced. For example: the string '(())()' is good, while the string
    '())' is not.
    Return 'Yes' if there's a way to make a good string, and return 'No' otherwise.
    '''
```

```python
assert match_parens(['()(', ')']) == 'Yes'
assert match_parens([')', ')']) == 'No'
```

Call:

```python
match_parens(['()', ')(', '()('])
```

In contract? (IN / OUT / UNSURE):

## Item 20

```python
def encode(message):
    """
    Write a function that takes a message, and encodes in such a 
    way that it swaps case of all letters, replaces all vowels in 
    the message with the letter that appears 2 places ahead of that 
    vowel in the english alphabet. 
    Assume only letters.
    """
```

```python
assert encode('test') == 'TGST'
assert encode('This is a message') == 'tHKS KS C MGSSCGG'
```

Call:

```python
encode('tseteEasu')
```

In contract? (IN / OUT / UNSURE):

## Item 21

Write a function to check if there is a subset with sum divisible by m.

```python
assert modular_sum([3, 1, 7, 5], 4, 6) == True
assert modular_sum([1, 7], 2, 5) == False
assert modular_sum([1, 6], 2, 5) == False
```

Call:

```python
modular_sum([1, 7, 7], 3, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 22

Write a python function to check if the string is a concatenation of another string.

```python
assert check_Concat("abcabcabc","abc") == True
assert check_Concat("abcab","abc") == False
assert check_Concat("aba","ab") == False
```

Call:

```python
check_Concat('abaabcabcabc', 'ab')
```

In contract? (IN / OUT / UNSURE):

## Item 23

Write a python function to find element at a given index after number of rotations.

```python
assert find_Element([1,2,3,4,5],[[0,2],[0,3]],2,1) == 3
assert find_Element([1,2,3,4],[[0,1],[0,2]],1,2) == 3
assert find_Element([1,2,3,4,5,6],[[0,1],[0,2]],1,1) == 1
```

Call:

```python
find_Element([1, 2, 3, 4, 5, 20], [[2, 2], [0, 3]], 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 24

Write a function to find the fixed point in the given array.

```python
assert find_fixed_point([-10, -1, 0, 3, 10, 11, 30, 50, 100],9) == 3
assert find_fixed_point([1, 2, 3, 4, 5, 6, 7, 8],8) == -1
assert find_fixed_point([0, 2, 5, 8, 17],5) == 0
```

Call:

```python
find_fixed_point([2, 2, 2], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 25

Write a function to check if the letters of a given string can be rearranged so that two characters that are adjacent to each other are different.

```python
assert rearange_string("aab")==('aba')
assert rearange_string("aabb")==('abab')
assert rearange_string("abccdd")==('cdabcd')
```

Call:

```python
rearange_string('baaaaabbaab')
```

In contract? (IN / OUT / UNSURE):

## Item 26

Write a function to abbreviate 'road' as 'rd.' in a given string.

```python
assert road_rd("ravipadu Road")==('ravipadu Rd.')
assert road_rd("palnadu Road")==('palnadu Rd.')
assert road_rd("eshwar enclave Road")==('eshwar enclave Rd.')
```

Call:

```python
road_rd('duu Roadravipadu Road')
```

In contract? (IN / OUT / UNSURE):

## Item 27

Write a function to check if a url is valid or not using regex.

```python
assert is_valid_URL("https://www.google.com") == True
assert is_valid_URL("https:/www.gmail.com") == False
assert is_valid_URL("https:// www.redit.com") == False
```

Call:

```python
is_valid_URL('https://www')
```

In contract? (IN / OUT / UNSURE):

## Item 28

Write a function to find the longest common subsequence for the given three string sequence.

```python
assert lcs_of_three('AGGT12', '12TXAYB', '12XBA', 6, 7, 5) == 2
assert lcs_of_three('Reels', 'Reelsfor', 'ReelsforReels', 5, 8, 13) == 5 
assert lcs_of_three('abcd1e2', 'bc12ea', 'bd1ea', 7, 6, 5) == 3
```

Call:

```python
lcs_of_three('Reels', 'ReGlAsfor', 'ReelforReels', 7, 9, 12)
```

In contract? (IN / OUT / UNSURE):

## Item 29

```python
def closest_integer(value):
    '''
    Create a function that takes a value (string) representing a number
    and returns the closest integer to it. If the number is equidistant
    from two integers, round it away from zero.

    Note:
    Rounding away from zero means that if the given number is equidistant
    from two integers, the one you should return is the one that is the
    farthest from zero.
    '''
```

```python
assert closest_integer('10') == 10
assert closest_integer('15.3') == 15
assert closest_integer('14.5') == 15
assert closest_integer('-14.5') == -15
```

Call:

```python
closest_integer('.5')
```

In contract? (IN / OUT / UNSURE):

## Item 30

```python
def any_int(x, y, z):
    '''
    Create a function that takes 3 numbers.
    Returns true if one of the numbers is equal to the sum of the other two, and all numbers are integers.
    Returns false in any other cases.
    '''
```

```python
assert any_int(5, 2, 7) == True
assert any_int(3, 2, 2) == False
assert any_int(3, -2, 1) == True
assert any_int(3.6, -2.2, 2) == False
```

Call:

```python
any_int(2, 0, 6)
```

In contract? (IN / OUT / UNSURE):

## Item 31

```python
def numerical_letter_grade(grades):
    """It is the last week of the semester and the teacher has to give the grades
    to students. The teacher has been making her own algorithm for grading.
    The only problem is, she has lost the code she used for grading.
    She has given you a list of GPAs for some students and you have to write 
    a function that can output a list of letter grades using the following table:
             GPA       |    Letter grade
              4.0                A+
            > 3.7                A 
            > 3.3                A- 
            > 3.0                B+
            > 2.7                B 
            > 2.3                B-
            > 2.0                C+
            > 1.7                C
            > 1.3                C-
            > 1.0                D+ 
            > 0.7                D 
            > 0.0                D-
              0.0                E
    """
```

```python
assert numerical_letter_grade([4.0, 3, 1.7, 2, 3.5]) == ['A+', 'B', 'C-', 'C', 'A-']
```

Call:

```python
numerical_letter_grade([3.11])
```

In contract? (IN / OUT / UNSURE):

## Item 32

Write a function that takes in a list and element and checks whether all items in the list are equal to the given element.

```python
assert check_element(["green", "orange", "black", "white"],'blue')==False
assert check_element([1,2,3,4],7)==False
assert check_element(["green", "green", "green", "green"],'green')==True
```

Call:

```python
check_element(['blackgreen', 4, 2, 3, 4], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 33

Write a function to find the previous palindrome of a specified number.

```python
assert previous_palindrome(99)==88
assert previous_palindrome(1221)==1111
assert previous_palindrome(120)==111
```

Call:

```python
previous_palindrome(677)
```

In contract? (IN / OUT / UNSURE):

## Item 34

```python
def file_name_check(file_name):
    """Create a function which takes a string representing a file's name, and returns
    'Yes' if the the file's name is valid, and returns 'No' otherwise.
    A file's name is considered to be valid if and only if all the following conditions 
    are met:
    - There should not be more than three digits ('0'-'9') in the file's name.
    - The file's name contains exactly one dot '.'
    - The substring before the dot should not be empty, and it starts with a letter from 
    the latin alphapet ('a'-'z' and 'A'-'Z').
    - The substring after the dot should be one of these: ['txt', 'exe', 'dll']
    """
```

```python
assert file_name_check('example.txt') == 'Yes'
assert file_name_check('1example.dll') == 'No'
```

Call:

```python
file_name_check('tkycc71example.dll')
```

In contract? (IN / OUT / UNSURE):

## Item 35

Write a python function to find element at a given index after number of rotations.

```python
assert find_Element([1,2,3,4,5],[[0,2],[0,3]],2,1) == 3
assert find_Element([1,2,3,4],[[0,1],[0,2]],1,2) == 3
assert find_Element([1,2,3,4,5,6],[[0,1],[0,2]],1,1) == 1
```

Call:

```python
find_Element([1, 2, 3, 4, 5, 6], [[2, 2], [2, 1]], 1, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 36

Write a function to find the longest subsequence such that the difference between adjacents is one for the given array.

```python
assert longest_subseq_with_diff_one([1, 2, 3, 4, 5, 3, 2], 7) == 6
assert longest_subseq_with_diff_one([10, 9, 4, 5, 4, 8, 6], 7) == 3
assert longest_subseq_with_diff_one([1, 2, 3, 2, 3, 7, 2, 1], 8) == 7
```

Call:

```python
longest_subseq_with_diff_one([10, 9, 7, 2, 4, 8, 6], 7)
```

In contract? (IN / OUT / UNSURE):

## Item 37

Write a function to find the maximum difference between the number of 0s and number of 1s in any sub-string of the given binary string.

```python
assert find_length("11000010001") == 6
assert find_length("10111") == 1
assert find_length("11011101100101") == 2
```

Call:

```python
find_length('00011010')
```

In contract? (IN / OUT / UNSURE):

## Item 38

Write a python function to find the maximum element in a sorted and rotated array.

```python
assert find_Max([2,3,5,6,9],0,4) == 9
assert find_Max([3,4,5,2,1],0,4) == 5
assert find_Max([1,2,3],0,2) == 3
```

Call:

```python
find_Max([3, 18, 2, 5, 3, 2, 20], 0, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 39

Write a python function to accept the strings which contains all vowels.

```python
assert check("SEEquoiaL") == 'accepted'
assert check('program') == "not accepted"
assert check('fine') == "not accepted"
```

Call:

```python
check('seeQUOIPROGfAM')
```

In contract? (IN / OUT / UNSURE):

## Item 40

```python
def monotonic(l: list):
    """Return True is list elements are monotonically increasing or decreasing.
    """
```

```python
assert monotonic([1, 2, 4, 20]) == True
assert monotonic([1, 20, 4, 10]) == False
assert monotonic([4, 1, 0, -10]) == True
```

Call:

```python
monotonic([1, 1, 3])
```

In contract? (IN / OUT / UNSURE):

## Item 41

Write a python function to accept the strings which contains all vowels.

```python
assert check("SEEquoiaL") == 'accepted'
assert check('program') == "not accepted"
assert check('fine') == "not accepted"
```

Call:

```python
check('SEEquiaL')
```

In contract? (IN / OUT / UNSURE):

## Item 42

Write a python function to check whether the given string is made up of two alternating characters or not.

```python
assert is_Two_Alter("abab") == True
assert is_Two_Alter("aaaa") == False
assert is_Two_Alter("xyz") == False
```

Call:

```python
is_Two_Alter('znz')
```

In contract? (IN / OUT / UNSURE):

## Item 43

Write a python function to find the first maximum length of even word.

```python
assert find_Max_Len_Even("python language") == "language"
assert find_Max_Len_Even("maximum even length") == "length"
assert find_Max_Len_Even("eve") == "-1"
```

Call:

```python
find_Max_Len_Even('maximum eveknn length')
```

In contract? (IN / OUT / UNSURE):

## Item 44

Write a python function to find the maximum element in a sorted and rotated array.

```python
assert find_Max([2,3,5,6,9],0,4) == 9
assert find_Max([3,4,5,2,1],0,4) == 5
assert find_Max([1,2,3],0,2) == 3
```

Call:

```python
find_Max([2, 2, 3, 3, 9], 0, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 45

Write a function to find the largest palindromic number in the given array.

```python
assert largest_palindrome([1, 232, 54545, 999991], 4) == 54545
assert largest_palindrome([1, 2, 3, 4, 5, 50], 6) == 5
assert largest_palindrome([1, 3, 7, 9, 45], 5)  == 9
```

Call:

```python
largest_palindrome([2, 45, 1202476], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 46

Write a python function to find the first maximum length of even word.

```python
assert find_Max_Len_Even("python language") == "language"
assert find_Max_Len_Even("maximum even length") == "length"
assert find_Max_Len_Even("eve") == "-1"
```

Call:

```python
find_Max_Len_Even(' l')
```

In contract? (IN / OUT / UNSURE):

## Item 47

Write a function to validate a gregorian date.

```python
assert check_date(11,11,2002)==True
assert check_date(13,11,2002)==False
assert check_date('11','11','2002')==True
```

Call:

```python
check_date('11', '1', '20002')
```

In contract? (IN / OUT / UNSURE):

## Item 48

```python
def vowels_count(s):
    """Write a function vowels_count which takes a string representing
    a word as input and returns the number of vowels in the string.
    Vowels in this case are 'a', 'e', 'i', 'o', 'u'. Here, 'y' is also a
    vowel, but only when it is at the end of the given word.
    """
```

```python
assert vowels_count('abcde') == 2
assert vowels_count('ACEDY') == 3
```

Call:

```python
vowels_count('oWTQQtfOteU')
```

In contract? (IN / OUT / UNSURE):

## Item 49

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(2703)
```

In contract? (IN / OUT / UNSURE):

## Item 50

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('D6N')
```

In contract? (IN / OUT / UNSURE):

## Item 51

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[1], [1, 2], [4, 1, 12], [7, 1, 2, 1, 1]], 4)
```

In contract? (IN / OUT / UNSURE):

## Item 52

Write a function to find the length of the longest increasing subsequence of the given sequence.

```python
assert longest_increasing_subsequence([10, 22, 9, 33, 21, 50, 41, 60]) == 5
assert longest_increasing_subsequence([3, 10, 2, 1, 20]) == 3
assert longest_increasing_subsequence([50, 3, 10, 7, 40, 80]) == 4 
```

Call:

```python
longest_increasing_subsequence([20, 29, 3, 10, 2])
```

In contract? (IN / OUT / UNSURE):

## Item 53

Write a function to find the maximum total path sum in the given triangle.

```python
assert max_path_sum([[1, 0, 0], [4, 8, 0], [1, 5, 3]], 2, 2) == 14
assert max_path_sum([[13, 0, 0], [7, 4, 0], [2, 4, 6]], 2, 2) == 24 
assert max_path_sum([[2, 0, 0], [11, 18, 0], [21, 25, 33]], 2, 2) == 53
```

Call:

```python
max_path_sum([[13, 0, 0], [7, 4, 0], [25, 4, 6]], 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 54

```python
def right_angle_triangle(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return True if the three
    sides form a right-angled triangle, False otherwise.
    A right-angled triangle is a triangle in which one angle is right angle or 
    90 degree.
    '''
```

```python
assert right_angle_triangle(3, 4, 5) == True
assert right_angle_triangle(1, 2, 3) == False
```

Call:

```python
right_angle_triangle(7, 5, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 55

Write a python function to check whether the triangle is valid or not if sides are given.

```python
assert check_Validity(1,2,3) == False
assert check_Validity(2,3,5) == False
assert check_Validity(7,10,5) == True
```

Call:

```python
check_Validity(6, 10, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 56

Write a function to find the maximum length of the subsequence with difference between adjacent elements for the given array.

```python
assert max_len_sub([2, 5, 6, 3, 7, 6, 5, 8], 8) == 5
assert max_len_sub([-2, -1, 5, -1, 4, 0, 3], 7) == 4
assert max_len_sub([9, 11, 13, 15, 18], 5) == 1
```

Call:

```python
max_len_sub([1, 0, 4, 5, -2, -1], 6)
```

In contract? (IN / OUT / UNSURE):

## Item 57

```python
def count_upper(s):
    """
    Given a string s, count the number of uppercase vowels in even indices.
    """
```

```python
assert count_upper('aBCdEf') == 1
assert count_upper('abcdefg') == 0
assert count_upper('dBBE') == 0
```

Call:

```python
count_upper('GFEDCBA')
```

In contract? (IN / OUT / UNSURE):

## Item 58

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('21')
```

In contract? (IN / OUT / UNSURE):

## Item 59

```python
def encode(message):
    """
    Write a function that takes a message, and encodes in such a 
    way that it swaps case of all letters, replaces all vowels in 
    the message with the letter that appears 2 places ahead of that 
    vowel in the english alphabet. 
    Assume only letters.
    """
```

```python
assert encode('test') == 'TGST'
assert encode('This is a message') == 'tHKS KS C MGSSCGG'
```

Call:

```python
encode('oseIIuIuS')
```

In contract? (IN / OUT / UNSURE):

## Item 60

Write a python function to find the maximum element in a sorted and rotated array.

```python
assert find_Max([2,3,5,6,9],0,4) == 9
assert find_Max([3,4,5,2,1],0,4) == 5
assert find_Max([1,2,3],0,2) == 3
```

Call:

```python
find_Max([2, 1, 5, 6, 9], 0, 2)
```

In contract? (IN / OUT / UNSURE):
